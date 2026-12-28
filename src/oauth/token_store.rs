//! Token persistence over any [`ColumnStore`], with entry-atomic refresh dedup.
//!
//! Records live in the `cf_oauth_tokens` column family (see
//! `storage::legacy_rocksdb::oauth_tokens_family`) under the `token:<user_id>:<provider>`
//! prefix. On-disk tokens are encrypted via
//! [`crate::keystore::SecretCryptor`], each bound to its user, provider and
//! field, so a ciphertext moved to another row or field does not open.
//! In-memory plaintext is held by [`super::DecryptedOauthRecord`] which
//! uses [`secrecy::SecretBox<String>`] for redaction.
//!
//! # Concurrent refresh
//!
//! `bearer_for` is the hot path. When the cached token is fresh
//! (expires > 60s from now) it returns immediately. Otherwise it
//! serializes refresh per `(user_id, provider)` key via
//! [`dashmap::DashMap`]'s entry-atomic API: two concurrent callers
//! find/insert the same `Arc<tokio::sync::Mutex<()>>`, one acquires the
//! lock and performs the HTTP refresh, the other waits and then re-reads
//! the fresh record.

use chrono::{Duration as ChronoDuration, Utc};
use dashmap::DashMap;
use secrecy::{ExposeSecret, SecretBox};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::keystore::SecretCryptor;
use crate::storage::{ColumnStore, FamilyKeyValueStore, KeyValueStore};

use super::{
    decode_oauth_record_with_fallback, DecryptedOauthRecord, OauthError, OauthProvider,
    OauthRecord, TokenSet,
};

/// Column family the OAuth subsystem stores into.
pub const CF_OAUTH_TOKENS: &str = "oauth_tokens";

/// Storage-key prefix for per-user, per-provider records.
pub const KEY_PREFIX_TOKEN: &[u8] = b"token:";

const FIELD_ACCESS: &str = "access";
const FIELD_REFRESH: &str = "refresh";

/// How close to expiry a token must be before `bearer_for` triggers a
/// proactive refresh. Tightened from a 5-minute buffer (r2) to 60s
/// after analysis — most session lifetimes are short, so a longer buffer
/// wastes refreshes; 60s still covers small clock skew.
pub const PROACTIVE_REFRESH_BUFFER_SECS: i64 = 60;

/// Persistence + refresh-dedup substrate for OAuth tokens.
pub struct TokenStore {
    kv: FamilyKeyValueStore,
    cryptor: SecretCryptor,
    /// Per-(user, provider) refresh mutexes. Entry-atomic via DashMap.
    refresh_locks: DashMap<(String, String), Arc<Mutex<()>>>,
}

impl TokenStore {
    /// Bind to the [`CF_OAUTH_TOKENS`] family of a shared store. On RocksDB
    /// the family must have been declared when the DB was opened, and a
    /// missing one fails here rather than on the first put; on redb the
    /// table is created.
    pub fn new(store: Arc<dyn ColumnStore>, cryptor: SecretCryptor) -> Result<Self, OauthError> {
        let kv = FamilyKeyValueStore::new(store, CF_OAUTH_TOKENS).map_err(storage_err)?;
        Ok(Self {
            kv,
            cryptor,
            refresh_locks: DashMap::new(),
        })
    }

    fn key(user_id: &str, provider: &str) -> Vec<u8> {
        let mut k = Vec::with_capacity(KEY_PREFIX_TOKEN.len() + user_id.len() + 1 + provider.len());
        k.extend_from_slice(KEY_PREFIX_TOKEN);
        k.extend_from_slice(user_id.as_bytes());
        k.push(b':');
        k.extend_from_slice(provider.as_bytes());
        k
    }

    /// What a sealed token is bound to: its storage key and its field.
    fn aad(user_id: &str, provider: &str, field: &str) -> Vec<u8> {
        let mut aad = Self::key(user_id, provider);
        aad.push(b':');
        aad.extend_from_slice(field.as_bytes());
        aad
    }

    fn seal(
        &self,
        rec: &DecryptedOauthRecord,
        field: &str,
        plain: &str,
    ) -> Result<Vec<u8>, OauthError> {
        self.cryptor
            .encrypt_content(plain, &Self::aad(&rec.veld_user_id, &rec.provider, field))
            .map_err(encryption_err)
    }

    fn open(
        &self,
        user_id: &str,
        provider: &str,
        field: &str,
        sealed: &[u8],
    ) -> Result<SecretBox<String>, OauthError> {
        self.cryptor
            .decrypt_content(sealed, &Self::aad(user_id, provider, field))
            .map(|plain| SecretBox::new(Box::new(plain)))
            .map_err(encryption_err)
    }

    /// Read the on-disk record and decrypt the token fields. Returns
    /// [`OauthError::NoRecord`] if absent or [`OauthError::MalformedRecord`]
    /// if any ciphertext field is empty (defensive — empty ciphertext
    /// usually indicates a write that failed half-way).
    pub fn read_decrypted(
        &self,
        user_id: &str,
        provider: &str,
    ) -> Result<DecryptedOauthRecord, OauthError> {
        let bytes = self
            .kv
            .get_bytes(&Self::key(user_id, provider))
            .map_err(storage_err)?
            .ok_or(OauthError::NoRecord)?;
        let (rec, _is_legacy) = decode_oauth_record_with_fallback(&bytes)?;
        if rec.access_token_ct.is_empty() || rec.refresh_token_ct.is_empty() {
            return Err(OauthError::MalformedRecord);
        }
        let access_token = self.open(user_id, provider, FIELD_ACCESS, &rec.access_token_ct)?;
        let refresh_token = self.open(user_id, provider, FIELD_REFRESH, &rec.refresh_token_ct)?;
        Ok(DecryptedOauthRecord {
            veld_user_id: rec.veld_user_id,
            provider: rec.provider,
            access_token,
            refresh_token,
            expires_at: rec.expires_at,
            scopes: rec.scopes,
            obtained_at: rec.obtained_at,
        })
    }

    /// Encrypt the token fields and persist the record under
    /// `token:<user_id>:<provider>` in [`CF_OAUTH_TOKENS`].
    pub fn write_encrypted(&self, rec: &DecryptedOauthRecord) -> Result<(), OauthError> {
        let access_ct = self.seal(rec, FIELD_ACCESS, rec.access_token.expose_secret())?;
        let refresh_ct = self.seal(rec, FIELD_REFRESH, rec.refresh_token.expose_secret())?;
        let on_disk = OauthRecord {
            veld_user_id: rec.veld_user_id.clone(),
            provider: rec.provider.clone(),
            access_token_ct: access_ct,
            refresh_token_ct: refresh_ct,
            expires_at: rec.expires_at,
            scopes: rec.scopes.clone(),
            obtained_at: rec.obtained_at,
        };
        let bytes = bincode::serde::encode_to_vec(&on_disk, bincode::config::standard())?;
        self.kv
            .put_bytes(&Self::key(&rec.veld_user_id, &rec.provider), &bytes)
            .map_err(storage_err)
    }

    /// Delete the stored record for `(user_id, provider)`. Used by the
    /// CLI `logout` flow after a successful provider-side revoke.
    pub fn delete(&self, user_id: &str, provider: &str) -> Result<(), OauthError> {
        self.kv
            .delete_bytes(&Self::key(user_id, provider))
            .map_err(storage_err)?;
        // Drop the refresh-mutex entry too; it's a slow-growing leak otherwise.
        self.refresh_locks
            .remove(&(user_id.to_string(), provider.to_string()));
        Ok(())
    }

    /// Return a usable access token for `(user_id, provider)`. Refreshes
    /// transparently when the stored token has < `PROACTIVE_REFRESH_BUFFER_SECS`
    /// of life remaining. Concurrent callers for the same key are
    /// serialized: only one HTTP refresh hits the provider.
    pub async fn bearer_for(
        &self,
        user_id: &str,
        provider: &dyn OauthProvider,
    ) -> Result<SecretBox<String>, OauthError> {
        let provider_name = provider.name().to_string();
        let rec = self.read_decrypted(user_id, &provider_name)?;
        if !needs_refresh(&rec) {
            return Ok(rec.access_token);
        }

        // Get-or-create the per-key mutex via DashMap's entry-atomic API
        // so we cannot race in two threads creating different Arcs.
        let lock = self
            .refresh_locks
            .entry((user_id.to_string(), provider_name.clone()))
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;

        // Re-read under the lock — another caller may have refreshed
        // already while we were waiting.
        let rec = self.read_decrypted(user_id, &provider_name)?;
        if !needs_refresh(&rec) {
            return Ok(rec.access_token);
        }

        let new_tokens = provider.refresh(&rec.refresh_token).await?;
        // Google sometimes omits a new refresh_token on refresh — fall
        // back to the previous one. The SecretBox<String> can't be
        // cloned, so re-wrap a fresh String built from the previous
        // plaintext.
        let new_refresh = match new_tokens.refresh_token {
            Some(s) => s,
            None => SecretBox::new(Box::new(rec.refresh_token.expose_secret().to_string())),
        };
        let updated = DecryptedOauthRecord {
            veld_user_id: rec.veld_user_id,
            provider: rec.provider,
            access_token: SecretBox::new(Box::new(
                new_tokens.access_token.expose_secret().to_string(),
            )),
            refresh_token: new_refresh,
            expires_at: new_tokens.expires_at,
            scopes: new_tokens.scopes,
            obtained_at: Utc::now(),
        };
        self.write_encrypted(&updated)?;
        Ok(updated.access_token)
    }

    /// Persist a brand-new token set from a successful `exchange_code`.
    pub fn install_initial(
        &self,
        user_id: &str,
        provider: &str,
        tokens: TokenSet,
    ) -> Result<(), OauthError> {
        let refresh = tokens.refresh_token.ok_or_else(|| {
            OauthError::Oauth2(
                "exchange_code did not return a refresh_token — Google requires \
                 access_type=offline + prompt=consent"
                    .to_string(),
            )
        })?;
        let rec = DecryptedOauthRecord {
            veld_user_id: user_id.to_string(),
            provider: provider.to_string(),
            access_token: tokens.access_token,
            refresh_token: refresh,
            expires_at: tokens.expires_at,
            scopes: tokens.scopes,
            obtained_at: Utc::now(),
        };
        self.write_encrypted(&rec)
    }
}

fn storage_err(e: anyhow::Error) -> OauthError {
    OauthError::Storage(format!("{e:#}"))
}

fn encryption_err(e: anyhow::Error) -> OauthError {
    OauthError::Encryption(format!("{e:#}"))
}

fn needs_refresh(rec: &DecryptedOauthRecord) -> bool {
    let remaining = rec.expires_at - Utc::now();
    remaining <= ChronoDuration::seconds(PROACTIVE_REFRESH_BUFFER_SECS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::StorageBackend;
    use crate::storage::test_support::{assert_both_backends, column_stores};
    use tempfile::TempDir;

    fn stores() -> Vec<(StorageBackend, TokenStore, TempDir)> {
        let stores: Vec<_> = column_stores(&[CF_OAUTH_TOKENS])
            .into_iter()
            .map(|(backend, columns, tmp)| {
                let cryptor = SecretCryptor::new(zeroize::Zeroizing::new([7u8; 32]));
                (backend, TokenStore::new(columns, cryptor).unwrap(), tmp)
            })
            .collect();
        assert_both_backends(&stores);
        stores
    }

    fn sample_record(user_id: &str, provider: &str) -> DecryptedOauthRecord {
        DecryptedOauthRecord {
            veld_user_id: user_id.to_string(),
            provider: provider.to_string(),
            access_token: SecretBox::new(Box::new("access-XYZ".to_string())),
            refresh_token: SecretBox::new(Box::new("refresh-XYZ".to_string())),
            expires_at: Utc::now() + ChronoDuration::hours(1),
            scopes: vec!["drive.readonly".to_string()],
            obtained_at: Utc::now(),
        }
    }

    fn raw_record(store: &TokenStore, user_id: &str) -> Vec<u8> {
        store
            .kv
            .get_bytes(&TokenStore::key(user_id, "gdrive"))
            .unwrap()
            .unwrap()
    }

    #[test]
    fn a_sealed_record_reads_back() {
        for (backend, store, _tmp) in stores() {
            store
                .write_encrypted(&sample_record("alice", "gdrive"))
                .unwrap();
            let got = store.read_decrypted("alice", "gdrive").unwrap();
            assert_eq!(got.veld_user_id, "alice", "{backend:?}");
            assert_eq!(got.provider, "gdrive", "{backend:?}");
            assert_eq!(got.access_token.expose_secret(), "access-XYZ");
            assert_eq!(got.refresh_token.expose_secret(), "refresh-XYZ");
            assert_eq!(got.scopes, vec!["drive.readonly".to_string()]);
        }
    }

    #[test]
    fn no_record_returns_no_record_error() {
        for (backend, store, _tmp) in stores() {
            let err = store.read_decrypted("bob", "gdrive").unwrap_err();
            assert!(
                matches!(err, OauthError::NoRecord),
                "{backend:?}: expected NoRecord, got {err:?}"
            );
        }
    }

    #[test]
    fn plaintext_tokens_are_not_in_the_stored_bytes() {
        for (backend, store, _tmp) in stores() {
            store
                .write_encrypted(&sample_record("alice", "gdrive"))
                .unwrap();
            let raw = raw_record(&store, "alice");
            let raw = String::from_utf8_lossy(&raw);
            assert!(!raw.contains("access-XYZ"), "{backend:?}");
            assert!(!raw.contains("refresh-XYZ"), "{backend:?}");
        }
    }

    #[test]
    fn a_record_copied_to_another_user_does_not_open() {
        for (backend, store, _tmp) in stores() {
            store
                .write_encrypted(&sample_record("alice", "gdrive"))
                .unwrap();
            store
                .kv
                .put_bytes(
                    &TokenStore::key("mallory", "gdrive"),
                    &raw_record(&store, "alice"),
                )
                .unwrap();
            assert!(
                matches!(
                    store.read_decrypted("mallory", "gdrive"),
                    Err(OauthError::Encryption(_))
                ),
                "{backend:?}"
            );
        }
    }

    #[test]
    fn delete_removes_record_and_refresh_lock() {
        for (backend, store, _tmp) in stores() {
            store
                .write_encrypted(&sample_record("alice", "gdrive"))
                .unwrap();
            store
                .refresh_locks
                .insert(("alice".into(), "gdrive".into()), Arc::new(Mutex::new(())));
            store.delete("alice", "gdrive").unwrap();
            assert!(
                matches!(
                    store.read_decrypted("alice", "gdrive"),
                    Err(OauthError::NoRecord)
                ),
                "{backend:?}"
            );
            assert!(!store
                .refresh_locks
                .contains_key(&("alice".into(), "gdrive".into())));
        }
    }

    #[test]
    fn malformed_record_when_ciphertext_empty() {
        for (backend, store, _tmp) in stores() {
            let bad = OauthRecord {
                veld_user_id: "alice".into(),
                provider: "gdrive".into(),
                access_token_ct: Vec::new(),
                refresh_token_ct: Vec::new(),
                expires_at: Utc::now() + ChronoDuration::hours(1),
                scopes: vec![],
                obtained_at: Utc::now(),
            };
            let bytes = bincode::serde::encode_to_vec(&bad, bincode::config::standard()).unwrap();
            store
                .kv
                .put_bytes(&TokenStore::key("alice", "gdrive"), &bytes)
                .unwrap();
            assert!(
                matches!(
                    store.read_decrypted("alice", "gdrive"),
                    Err(OauthError::MalformedRecord)
                ),
                "{backend:?}"
            );
        }
    }
}
