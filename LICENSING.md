# Licensing

veld is open source. The licence in [LICENSE](LICENSE) is the GNU Affero General
Public License, version 3 or later — the default grant that comes with the
repository. It lets you install, run, read, modify, redistribute and host veld,
including commercially, subject to the AGPL's conditions (chiefly: if you run a
modified veld as a service over a network, offer its source to your users).

If your organisation cannot take AGPL, there is one alternative: the
[PolyForm Internal Use License 1.0.0](https://polyformproject.org/licenses/internal-use/1.0.0/),
granted by written agreement. See section 2.

## 1. AGPL-3.0-or-later (the default)

[LICENSE](LICENSE) is the GNU Affero General Public License, version 3 or later,
in its canonical FSF text. If you do nothing else, this is the licence you hold.

The AGPL is the copyleft licence chosen for veld because veld is a network service:
the AGPL's section 13 is the clause that requires a modified veld offered over a
network to publish its source. That is the behaviour a memory server should have —
a fork that improves the recall path cannot be taken closed-source and run for
profit without the users of that fork being offered the improvement.

SPDX identifier: `AGPL-3.0-or-later`.

## 2. PolyForm Internal Use License 1.0.0, by agreement

Internal business use is licensed under the
[PolyForm Internal Use License 1.0.0](https://polyformproject.org/licenses/internal-use/1.0.0/),
a fixed, published text, granted by a one-page written agreement naming the licensee,
the components, the versions, the term and the fee. There is no negotiation of the
licence text.

PolyForm Internal Use does not cover hosting for third parties or redistribution.
Those remain a matter for a separate agreement, or are covered by the AGPL grant in
section 1, which does permit both.

Contact: **john@portll.net**

## 3. What changed, and when

Before this relicensing, veld was published under the Veld Evaluation Licence 1.0
(personal, revocable, non-transferable, and not permitting commercial use,
modification, derivative works, redistribution, hosting, or use to provide a service
to anyone else). That licence is retained verbatim as
[LICENSE-EVALUATION-1.0.txt](LICENSE-EVALUATION-1.0.txt) for the record.

Relicensing is not retroactive. Any copy obtained under the evaluation licence keeps
those terms; the AGPL grant applies from the release that carries it. The first
public release under the AGPL is **v0.8.2**.

## Upstream components

veld is a derivative work of [shodh-memory](https://github.com/varun29ankuS/shodh-memory)
by Varun Sharma and contributors, licensed under the **Apache License 2.0**.

Those upstream portions remain under Apache-2.0 and remain available from the upstream
repository under that licence. Apache-2.0 section 2 grants the right to sublicense
derivative works, and section 4 permits different licence terms for the derivative work
as a whole, provided its conditions are met for the Apache-licensed material; that is
the basis for offering the combined work under the AGPL. The AGPL is compatible with
Apache-2.0 in this direction: Apache-2.0 permits relicensing of the combined work
under AGPL-3.0-or-later, and AGPL-3.0 section 13 expressly contemplates combination
with Apache-2.0 licensed material. See [NOTICE](NOTICE) for the full attribution,
which must be retained in redistributions under Apache-2.0 section 4.

names those portions as an Excluded Component and does not restrict the Apache-2.0
grant in them. See [NOTICE](NOTICE) for the full attribution, which must be retained in
redistributions under Apache-2.0 section 4.

## Third-party dependencies

All 719 crates in `Cargo.lock` were resolved and checked. Every one is permissively
licensed (MIT, Apache-2.0, ISC, BSD, Zlib, Unicode-3.0, CC0 or CDLA-Permissive-2.0),
with these dual/triple-licensed cases, where the permissive option is elected:

| Dependency | Declared | Elected |
## History

While this repository was private, its tree carried the Business Source License 1.1 and
then the AGPL-3.0-or-later text. No public release was made under either. Any copy
obtained under those terms keeps them; relicensing is not retroactive and does not
revoke a grant already made. The repository was first made public under the evaluation
licence on 2026-10-11, and is published under the AGPL from v0.8.2.

- **`BSL-1.0` is the Boost Software License**, not the Business Source License. Boost is
  permissive. The two abbreviations differ by one letter and mean opposite things.
- **MPL-2.0** is file-level weak copyleft. The obligation applies only to modifications
  of those files, which this project does not make.

## History

While this repository was private, its tree carried the Business Source License 1.1 and
then the AGPL-3.0-or-later text. No public release was made under either. Any copy
obtained under those terms keeps them; relicensing is not retroactive and does not
revoke a grant already made. The repository was first made public under the evaluation
licence on 2026-10-11.
