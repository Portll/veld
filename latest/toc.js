// Populate the sidebar
//
// This is a script, and not included directly in the page, to control the total size of the book.
// The TOC contains an entry for each page, so if each page includes a copy of the TOC,
// the total size of the page becomes O(n**2).
class MDBookSidebarScrollbox extends HTMLElement {
    constructor() {
        super();
    }
    connectedCallback() {
        this.innerHTML = '<ol class="chapter"><li class="chapter-item expanded affix "><a href="intro.html">Introduction</a></li><li class="chapter-item expanded affix "><a href="quickstart.html">Quickstart</a></li><li class="chapter-item expanded affix "><a href="faq.html">FAQ</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded affix "><li class="part-title">Architecture</li><li class="chapter-item expanded "><a href="architecture/overview.html"><strong aria-hidden="true">1.</strong> Overview</a></li><li class="chapter-item expanded "><a href="architecture/retrieval.html"><strong aria-hidden="true">2.</strong> Retrieval pipeline</a></li><li class="chapter-item expanded "><a href="architecture/storage.html"><strong aria-hidden="true">3.</strong> Storage</a></li><li class="chapter-item expanded "><a href="architecture/memory-tiers.html"><strong aria-hidden="true">4.</strong> Memory tiers</a></li><li class="chapter-item expanded "><a href="architecture/consolidation.html"><strong aria-hidden="true">5.</strong> Consolidation</a></li><li class="chapter-item expanded "><a href="architecture/ingest.html"><strong aria-hidden="true">6.</strong> Ingest</a></li><li class="chapter-item expanded "><a href="architecture/change-records.html"><strong aria-hidden="true">7.</strong> Change records</a></li><li class="chapter-item expanded "><a href="architecture/intent-log.html"><strong aria-hidden="true">8.</strong> Intent log</a></li><li class="chapter-item expanded "><a href="architecture/knowledge-graph.html"><strong aria-hidden="true">9.</strong> Knowledge graph</a></li><li class="chapter-item expanded "><a href="architecture/alignment.html"><strong aria-hidden="true">10.</strong> Alignment</a></li><li class="chapter-item expanded "><a href="architecture/embedding-spaces.html"><strong aria-hidden="true">11.</strong> Embedding spaces</a></li><li class="chapter-item expanded "><a href="architecture/wiki-render.html"><strong aria-hidden="true">12.</strong> Wiki render</a></li><li class="chapter-item expanded "><a href="architecture/epistemic-hygiene.html"><strong aria-hidden="true">13.</strong> Epistemic hygiene</a></li><li class="chapter-item expanded "><a href="architecture/dials.html"><strong aria-hidden="true">14.</strong> Cognitive dials</a></li><li class="chapter-item expanded "><a href="architecture/instance-registry.html"><strong aria-hidden="true">15.</strong> Instance registry</a></li><li class="chapter-item expanded "><a href="architecture/replication.html"><strong aria-hidden="true">16.</strong> Live replication</a></li><li class="chapter-item expanded "><a href="architecture/module-index.html"><strong aria-hidden="true">17.</strong> Module index</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded affix "><li class="part-title">Reference</li><li class="chapter-item expanded "><a href="reference/http-api.html"><strong aria-hidden="true">18.</strong> HTTP API</a></li><li class="chapter-item expanded "><a href="reference/schemas.html"><strong aria-hidden="true">19.</strong> HTTP API schemas</a></li><li class="chapter-item expanded "><a href="reference/mcp-tools.html"><strong aria-hidden="true">20.</strong> MCP tools</a></li><li class="chapter-item expanded "><a href="reference/config.html"><strong aria-hidden="true">21.</strong> Configuration</a></li><li class="chapter-item expanded "><a href="reference/cli.html"><strong aria-hidden="true">22.</strong> CLI</a></li><li class="chapter-item expanded "><a href="reference/errors.html"><strong aria-hidden="true">23.</strong> Errors</a></li><li class="chapter-item expanded "><a href="reference/metrics.html"><strong aria-hidden="true">24.</strong> Metrics</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded affix "><li class="part-title">Guides</li><li class="chapter-item expanded "><a href="guides/claude-code-integration.html"><strong aria-hidden="true">25.</strong> Claude Code integration</a></li><li class="chapter-item expanded "><a href="guides/vscode-copilot.html"><strong aria-hidden="true">26.</strong> VS Code Copilot</a></li><li class="chapter-item expanded "><a href="guides/cursor-integration.html"><strong aria-hidden="true">27.</strong> Cursor integration</a></li><li class="chapter-item expanded "><a href="guides/deploying.html"><strong aria-hidden="true">28.</strong> Deploying</a></li><li class="chapter-item expanded "><a href="guides/network-access.html"><strong aria-hidden="true">29.</strong> Network access</a></li><li class="chapter-item expanded "><a href="guides/relational-backends.html"><strong aria-hidden="true">30.</strong> Relational backends</a></li><li class="chapter-item expanded "><a href="guides/tuning-retrieval.html"><strong aria-hidden="true">31.</strong> Tuning retrieval</a></li><li class="chapter-item expanded "><a href="guides/multi-tenant.html"><strong aria-hidden="true">32.</strong> Multi-tenant</a></li><li class="chapter-item expanded "><a href="guides/zenoh-robotics.html"><strong aria-hidden="true">33.</strong> Zenoh / robotics</a></li><li class="chapter-item expanded "><a href="guides/python-bindings.html"><strong aria-hidden="true">34.</strong> Python bindings</a></li><li class="chapter-item expanded "><a href="guides/scale-and-migration.html"><strong aria-hidden="true">35.</strong> Scale and migration</a></li><li class="chapter-item expanded "><a href="guides/tool-coupling.html"><strong aria-hidden="true">36.</strong> Tool coupling</a></li><li class="chapter-item expanded "><a href="guides/encoding-conventions.html"><strong aria-hidden="true">37.</strong> Encoding conventions</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded affix "><li class="part-title">Schema</li><li class="chapter-item expanded "><a href="schema/changelog.html"><strong aria-hidden="true">38.</strong> Version changelog</a></li><li class="chapter-item expanded "><a href="schema/migrations.html"><strong aria-hidden="true">39.</strong> Migrations</a></li><li class="chapter-item expanded "><a href="schema/page-contract.html"><strong aria-hidden="true">40.</strong> Page contract</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded affix "><li class="part-title">Decisions</li><li class="chapter-item expanded "><a href="decisions/index.html"><strong aria-hidden="true">41.</strong> Index</a></li><li class="chapter-item expanded "><a href="decisions/0001-redb-migration.html"><strong aria-hidden="true">42.</strong> 0001 — Redb migration</a></li><li class="chapter-item expanded "><a href="decisions/0002-llm-wiki-dual-pathway.html"><strong aria-hidden="true">43.</strong> 0002 — LLM wiki dual-pathway</a></li><li class="chapter-item expanded "><a href="decisions/0003-epistemic-hygiene-location.html"><strong aria-hidden="true">44.</strong> 0003 — Epistemic hygiene location</a></li><li class="chapter-item expanded "><a href="decisions/0004-docs-sidecar-stack.html"><strong aria-hidden="true">45.</strong> 0004 — Docs sidecar stack</a></li><li class="chapter-item expanded "><a href="decisions/0005-facts-purge-and-narratives.html"><strong aria-hidden="true">46.</strong> 0005 — Facts purge and narratives</a></li><li class="chapter-item expanded "><a href="decisions/0006-backend-parity-and-on-demand-migration.html"><strong aria-hidden="true">47.</strong> 0006 — Backend parity and on-demand migration</a></li><li class="chapter-item expanded "><a href="decisions/0007-rocksdb-default-engine.html"><strong aria-hidden="true">48.</strong> 0007 — RocksDB default engine</a></li><li class="chapter-item expanded "><a href="decisions/0008-local-ipc-transport.html"><strong aria-hidden="true">49.</strong> 0008 — Local IPC transport</a></li><li class="chapter-item expanded "><a href="decisions/0009-index-text-derived-not-stored.html"><strong aria-hidden="true">50.</strong> 0009 — Index text derived, not stored</a></li><li class="chapter-item expanded "><a href="guides/redb-soak-log.html"><strong aria-hidden="true">51.</strong> redb live soak log</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded affix "><li class="part-title">Operations</li><li class="chapter-item expanded "><a href="security.html"><strong aria-hidden="true">52.</strong> Security</a></li><li class="chapter-item expanded "><a href="benchmarks.html"><strong aria-hidden="true">53.</strong> Benchmarks</a></li><li class="chapter-item expanded "><a href="contributing.html"><strong aria-hidden="true">54.</strong> Contributing</a></li><li class="chapter-item expanded affix "><li class="spacer"></li><li class="chapter-item expanded "><a href="glossary.html"><strong aria-hidden="true">55.</strong> Glossary</a></li><li class="chapter-item expanded "><a href="changelog.html"><strong aria-hidden="true">56.</strong> Changelog</a></li></ol>';
        // Set the current, active page, and reveal it if it's hidden
        let current_page = document.location.href.toString().split("#")[0].split("?")[0];
        if (current_page.endsWith("/")) {
            current_page += "index.html";
        }
        var links = Array.prototype.slice.call(this.querySelectorAll("a"));
        var l = links.length;
        for (var i = 0; i < l; ++i) {
            var link = links[i];
            var href = link.getAttribute("href");
            if (href && !href.startsWith("#") && !/^(?:[a-z+]+:)?\/\//.test(href)) {
                link.href = path_to_root + href;
            }
            // The "index" page is supposed to alias the first chapter in the book.
            if (link.href === current_page || (i === 0 && path_to_root === "" && current_page.endsWith("/index.html"))) {
                link.classList.add("active");
                var parent = link.parentElement;
                if (parent && parent.classList.contains("chapter-item")) {
                    parent.classList.add("expanded");
                }
                while (parent) {
                    if (parent.tagName === "LI" && parent.previousElementSibling) {
                        if (parent.previousElementSibling.classList.contains("chapter-item")) {
                            parent.previousElementSibling.classList.add("expanded");
                        }
                    }
                    parent = parent.parentElement;
                }
            }
        }
        // Track and set sidebar scroll position
        this.addEventListener('click', function(e) {
            if (e.target.tagName === 'A') {
                sessionStorage.setItem('sidebar-scroll', this.scrollTop);
            }
        }, { passive: true });
        var sidebarScrollTop = sessionStorage.getItem('sidebar-scroll');
        sessionStorage.removeItem('sidebar-scroll');
        if (sidebarScrollTop) {
            // preserve sidebar scroll position when navigating via links within sidebar
            this.scrollTop = sidebarScrollTop;
        } else {
            // scroll sidebar to current active section when navigating via "next/previous chapter" buttons
            var activeSection = document.querySelector('#sidebar .active');
            if (activeSection) {
                activeSection.scrollIntoView({ block: 'center' });
            }
        }
        // Toggle buttons
        var sidebarAnchorToggles = document.querySelectorAll('#sidebar a.toggle');
        function toggleSection(ev) {
            ev.currentTarget.parentElement.classList.toggle('expanded');
        }
        Array.from(sidebarAnchorToggles).forEach(function (el) {
            el.addEventListener('click', toggleSection);
        });
    }
}
window.customElements.define("mdbook-sidebar-scrollbox", MDBookSidebarScrollbox);
