
window.ChequiShap = (function () {
    const API = "/api";
    const state = {
        target: "t2m_min",
        caseId: "typical_p25",
        dashboard: [],
        data: null
    };

    const elements = {};

    function getElements() {
        elements.target = document.getElementById("shap-target");
        elements.case = document.getElementById("shap-case");
        elements.summary = document.getElementById("shap-summary-image");
        elements.waterfall = document.getElementById("shap-waterfall-image");
        elements.placeholder = document.getElementById("shap-waterfall-placeholder");
        elements.details = document.getElementById("shap-case-details");
        elements.metrics = document.getElementById("shap-metrics");
        elements.importance = document.getElementById("shap-importance");
    }

    async function fetchJSON(url) {
        const response = await fetch(url);

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${url}`);
        }

        return response.json();
    }

    function getImageUrl(path) {
        // dashboard.json stores paths as images/file.png.
        // Flask serves directly from outputs/images/.
        const filename = path.split("/").pop();

        return `${API}/shap-images/${encodeURIComponent(filename)}`;
    }

    function getDashboardItem(title, target, caseId = null) {
        return state.dashboard.find(item => {
            if (item.target !== target || item.title !== title) {
                return false;
            }

            if (caseId && !item.title.includes(caseId)) {
                return false;
            }

            return true;
        });
    }

    function getWaterfallItem() {
        const title = `SHAP waterfall - ${state.caseId}`;

        return getDashboardItem(title, state.target);
    }

    function updateImage(img, item, placeholder = null) {
        if (!img) return;

        if (!item || !item.path) {
            img.removeAttribute("src");
            img.style.display = "none";

            if (placeholder) {
                placeholder.style.display = "block";
                placeholder.textContent = "Image not available for this case.";
            }

            return;
        }

        img.style.display = "none";

        if (placeholder) {
            placeholder.style.display = "block";
            placeholder.textContent = "Loading image...";
        }

        img.onload = () => {
            img.style.display = "block";

            if (placeholder) {
                placeholder.style.display = "none";
            }
        };

        img.onerror = () => {
            img.style.display = "none";

            if (placeholder) {
                placeholder.style.display = "block";
                placeholder.textContent =
                    `Could not load image: ${item.path}`;
            }

            console.error("SHAP image not found:", item.path);
        };

        img.src = getImageUrl(item.path);
    }

    function renderSummary() {
        const item = getDashboardItem(
            "SHAP summary (beeswarm)",
            state.target
        );

        updateImage(elements.summary, item);
    }

    function renderWaterfall() {
        const item = getWaterfallItem();

        updateImage(
            elements.waterfall,
            item,
            elements.placeholder
        );
    }

    function renderCaseOptions() {
        if (!elements.case) return;

        const cases = state.dashboard
            .filter(item =>
                item.target === state.target &&
                item.title.startsWith("SHAP waterfall - ")
            )
            .map(item => ({
                id: item.title.replace("SHAP waterfall - ", ""),
                path: item.path
            }));

        const previousCase = state.caseId;

        elements.case.innerHTML = "";

        cases.forEach(item => {
            const option = document.createElement("option");
            option.value = item.id;
            option.textContent = getCaseLabel(item.id);
            elements.case.appendChild(option);
        });

        const stillAvailable = cases.some(item => item.id === previousCase);

        state.caseId = stillAvailable
            ? previousCase
            : cases.length
                ? cases[0].id
                : null;

        elements.case.value = state.caseId || "";
        elements.case.disabled = cases.length === 0;
    }

    function getCaseLabel(id) {
        const labels = {
            typical_p25: "Typical case (P25)",
            typical_p75: "Typical case (P75)",
            most_uncertain: "Most uncertain prediction",
            missed_event: "Missed rainfall event",
            false_alarm: "False rainfall alarm",
            largest_overestimate: "Largest overestimate",
            largest_underestimate: "Largest underestimate"
        };

        return labels[id] || id.replaceAll("_", " ");
    }

    function renderCaseDetails() {
        if (!elements.details) return;

        const item = getWaterfallItem();

        if (!item) {
            elements.details.innerHTML =
                "<p class='muted'>No explanation available for this case.</p>";
            return;
        }

        const localData = state.data?.local?.find(
            entry => entry.id === state.caseId
        );

        let html = `
            <h3>${getCaseLabel(state.caseId)}</h3>
            <p>${item.what || ""}</p>
            <p>${item.obs || ""}</p>
            <p><strong>Practical interpretation:</strong>
                ${item.practical || ""}
            </p>
        `;

        if (localData) {
            html += `
                <dl class="kv">
                    <dt>Date</dt>
                    <dd>${localData.date || "—"}</dd>

                    <dt>Municipality</dt>
                    <dd>${localData.municipio || "—"}</dd>

                    <dt>Predicted value</dt>
                    <dd>${formatNumber(localData.pred)}</dd>

                    <dt>Observed value</dt>
                    <dd>${formatNumber(localData.actual)}</dd>
                </dl>

                <h4>Positive contributions</h4>
                <p>${localData.top_positive || "—"}</p>

                <h4>Negative contributions</h4>
                <p>${localData.top_negative || "—"}</p>
            `;
        }

        elements.details.innerHTML = html;
    }

    function formatNumber(value) {
        if (typeof value !== "number") return "—";
        return value.toFixed(3);
    }

    function renderMetrics() {
        if (!elements.metrics || !state.data) return;

        const metrics = [
            ["Test observations", state.data.n_test],
            ["Base value", formatNumber(state.data.base_value)],
            ["Stability (rho)", formatNumber(state.data.stability_rho)],
            ["Top 1 impact", `${(state.data.top1_share * 100).toFixed(1)}%`],
            ["Top 5 impact", `${(state.data.top5_mass * 100).toFixed(1)}%`],
            ["Top 10 impact", `${(state.data.top10_mass * 100).toFixed(1)}%`]
        ];

        elements.metrics.innerHTML = metrics.map(([label, value]) => `
            <article class="card">
                <header><h3>${label}</h3></header>
                <p><strong>${value ?? "—"}</strong></p>
            </article>
        `).join("");
    }

    function renderImportance() {
        if (!elements.importance || !state.data?.importance) return;
        if (typeof Plotly === "undefined") return;

        const entries = Object.entries(state.data.importance)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 15);

        const trace = {
            type: "bar",
            orientation: "h",
            x: entries.map(item => item[1]),
            y: entries.map(item => item[0]),
            marker: { color: "#1e6a35" }
        };

        const layout = {
            margin: { l: 160, r: 30, t: 20, b: 50 },
            xaxis: { title: "Mean |SHAP value|" },
            yaxis: { autorange: "reversed" },
            showlegend: false,
            autosize: true
        };

        Plotly.newPlot(
            elements.importance,
            [trace],
            layout,
            { responsive: true, displayModeBar: false }
        );
    }

    async function loadTarget() {
        try {
            const target = state.target;

            state.data = await fetchJSON(`${API}/shap-data/${target}`);

            renderMetrics();
            renderImportance();
            renderSummary();
            renderCaseOptions();

            state.caseId = elements.case.value || state.caseId;

            renderCaseDetails();
            renderWaterfall();

        } catch (error) {
            console.error("Error loading SHAP target:", error);
        }
    }

    function onTargetChange() {
        state.target = elements.target.value;
        loadTarget();
    }

    function onCaseChange() {
        state.caseId = elements.case.value;

        renderCaseDetails();
        renderWaterfall();
    }

    async function init() {
        getElements();

        try {
            state.dashboard = await fetchJSON(`${API}/shap-dashboard`);

            if (!Array.isArray(state.dashboard)) {
                throw new Error("Unexpected dashboard.json structure.");
            }

            elements.target?.addEventListener("change", onTargetChange);
            elements.case?.addEventListener("change", onCaseChange);

            state.target = elements.target?.value || "t2m_min";

            await loadTarget();

        } catch (error) {
            console.error("SHAP initialization error:", error);
        }
    }

    return { init };
})();
