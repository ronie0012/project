const API_URL = "/api/scan";
const POLL_INTERVAL_MS = 3000;

const els = {
    statusPill: document.getElementById("status-pill"),
    statusText: document.getElementById("system-status-text"),
    lastUpdated: document.getElementById("last-updated-time"),
    scanInterval: document.getElementById("scan-interval"),
    scanCount: document.getElementById("scan-count"),
    topRiskCoin: document.getElementById("top-risk-coin"),
    topRiskCopy: document.getElementById("top-risk-copy"),
    topRiskScore: document.getElementById("top-risk-score"),
    topRiskAlerts: document.getElementById("top-risk-alerts"),
    sumTotal: document.getElementById("sum-total"),
    sumNormal: document.getElementById("sum-normal"),
    sumElevated: document.getElementById("sum-elevated"),
    sumAlerts: document.getElementById("sum-alerts"),
    cardsContainer: document.getElementById("cards-container"),
    loader: document.getElementById("loader"),
    emptyState: document.getElementById("empty-state"),
    statusBanner: document.getElementById("status-banner"),
    filterButtons: document.querySelectorAll(".filter-btn"),
    searchInput: document.getElementById("search-input"),
    template: document.getElementById("coin-card-template"),
};

let currentData = null;
let activeFilter = "all";
let isFetching = false;
const cardRegistry = new Map();

function init() {
    bindEvents();
    pollData();
    window.setInterval(pollData, POLL_INTERVAL_MS);
}

function bindEvents() {
    els.filterButtons.forEach((button) => {
        button.addEventListener("click", () => {
            els.filterButtons.forEach((item) => item.classList.remove("active"));
            button.classList.add("active");
            activeFilter = button.dataset.filter;
            renderCards();
        });
    });

    els.searchInput.addEventListener("input", () => {
        renderCards();
    });
}

async function pollData() {
    if (isFetching) {
        return;
    }

    isFetching = true;

    try {
        const response = await fetch(API_URL, { cache: "no-store" });
        if (!response.ok) {
            throw new Error(`API returned ${response.status}`);
        }

        const payload = await response.json();
        currentData = payload;
        renderDashboard();
    } catch (error) {
        showBanner("Unable to reach the live scan API. The dashboard will retry automatically.", true);
        setStatus("error", "Connection issue");
        console.error(error);
    } finally {
        isFetching = false;
    }
}

function renderDashboard() {
    if (!currentData) {
        return;
    }

    const { status, summary, results, last_updated: lastUpdated } = currentData;

    setStatus(status, statusLabel(status));
    els.scanInterval.textContent = `${currentData.scan_interval_seconds || "--"}s`;
    els.lastUpdated.textContent = lastUpdated || "Waiting for first scan";
    els.scanCount.textContent = `${currentData.scan_count || 0} scans`;

    els.sumTotal.textContent = summary?.total ?? 0;
    els.sumNormal.textContent = summary?.normal ?? 0;
    els.sumElevated.textContent = summary?.elevated ?? 0;
    els.sumAlerts.textContent = summary?.alerts ?? 0;
    els.topRiskAlerts.textContent = summary?.alerts ?? 0;

    updateSpotlight(results || [], status);
    updateBanner(status);

    const hasResults = Array.isArray(results) && results.length > 0;
    els.loader.classList.toggle("hidden", hasResults || status === "error");

    renderCards();
}

function setStatus(state, label) {
    els.statusPill.dataset.state = state;
    els.statusText.textContent = label;
}

function statusLabel(state) {
    if (state === "scanning") {
        return "Scanning live market data";
    }

    if (state === "running") {
        return "Monitor online";
    }

    if (state === "error") {
        return "Scanner needs attention";
    }

    return "Initializing models";
}

function updateBanner(status) {
    if (status === "error") {
        showBanner(currentData.error_message || "Scanner hit an error while loading models or scanning data.", true);
        return;
    }

    if (status === "scanning") {
        showBanner("A live scan is currently in progress. Cards below show the latest completed snapshot.", false);
        return;
    }

    hideBanner();
}

function showBanner(message, isError) {
    els.statusBanner.textContent = message;
    els.statusBanner.classList.remove("hidden", "error");
    if (isError) {
        els.statusBanner.classList.add("error");
    }
}

function hideBanner() {
    els.statusBanner.classList.add("hidden");
    els.statusBanner.classList.remove("error");
}

function updateSpotlight(results, status) {
    if (!results.length) {
        els.topRiskCoin.textContent = status === "error" ? "Scanner error" : "Awaiting data";
        els.topRiskScore.textContent = "--";
        els.topRiskCopy.textContent = status === "error"
            ? (currentData.error_message || "The background scanner could not complete its latest cycle.")
            : "The first live scan is still building a market snapshot.";
        return;
    }

    const leader = [...results].sort((a, b) => b.ensemble_score - a.ensemble_score)[0];
    const risk = getRiskMeta(leader.ensemble_score);
    const direction = leader.price_change_24h >= 0 ? "up" : "down";

    els.topRiskCoin.textContent = leader.coin;
    els.topRiskScore.textContent = leader.ensemble_score.toFixed(3);
    els.topRiskCopy.textContent =
        `${risk.label} profile. ${leader.coin} is ${direction} ${formatSignedPercent(leader.price_change_24h)} ` +
        `with volume running at ${formatNumber(leader.volume_ratio, 2)}x normal activity.`;
}

function renderCards() {
    const filtered = getFilteredResults();
    const shouldShowEmpty = currentData && (currentData.results || []).length > 0 && filtered.length === 0;
    els.emptyState.classList.toggle("hidden", !shouldShowEmpty);

    const visibleTickers = new Set(filtered.map((item) => item.ticker));

    cardRegistry.forEach((card, ticker) => {
        if (!visibleTickers.has(ticker)) {
            card.remove();
            cardRegistry.delete(ticker);
        }
    });

    filtered.forEach((item, index) => {
        let card = cardRegistry.get(item.ticker);
        const isNewCard = !card;

        if (!card) {
            const node = els.template.content.cloneNode(true);
            card = node.querySelector(".crypto-card");
            cardRegistry.set(item.ticker, card);
        }

        const risk = getRiskMeta(item.ensemble_score);
        const priceChange = Number(item.price_change_24h || 0);

        card.classList.remove("state-normal", "state-watch", "state-alert");
        card.classList.add(`state-${risk.state}`);
        card.style.setProperty("--delay", isNewCard ? `${index * 35}ms` : "0ms");

        card.querySelector(".coin-symbol").textContent = item.coin;
        card.querySelector(".coin-ticker").textContent = item.ticker;
        card.querySelector(".latest-timestamp").textContent = item.latest_date || "Latest candle";

        const badge = card.querySelector(".risk-badge");
        badge.textContent = risk.label;
        badge.classList.remove("state-normal", "state-watch", "state-alert");
        badge.classList.add(`state-${risk.state}`);

        card.querySelector(".coin-price").textContent = `$${formatNumber(item.current_price, 4)}`;

        const changeEl = card.querySelector(".coin-change");
        changeEl.textContent = `${formatSignedPercent(priceChange)} 24h`;
        changeEl.classList.remove("positive", "negative");
        changeEl.classList.add(priceChange >= 0 ? "positive" : "negative");

        card.querySelector(".vol-ratio").textContent = `${formatNumber(item.volume_ratio, 2)}x`;
        card.querySelector(".coin-rsi").textContent = item.rsi == null ? "--" : formatNumber(item.rsi, 1);
        card.querySelector(".window-alerts").textContent = `${item.alerts_in_window || 0} / 5`;

        fillModelRow(card, "if", item.if_score, item.if_pred);
        fillModelRow(card, "ae", item.ae_score, item.ae_pred);
        fillModelRow(card, "rf", item.rf_score, item.rf_pred);

        const ensembleValue = card.querySelector(".ensemble-value");
        ensembleValue.textContent = item.ensemble_score.toFixed(3);
        ensembleValue.style.color = risk.color;

        card.querySelector(".ensemble-caption").textContent = risk.caption;

        const ensembleBar = card.querySelector(".ensemble-bar-fill");
        ensembleBar.style.width = `${clampScore(item.ensemble_score) * 100}%`;
        ensembleBar.style.background = risk.gradient;
        ensembleBar.style.boxShadow = risk.glow;

        els.cardsContainer.appendChild(card);
    });
}

function fillModelRow(node, prefix, rawScore, prediction) {
    const score = clampScore(rawScore);
    const danger = Number(prediction) === 1;
    const color = danger ? "var(--danger)" : "var(--normal)";
    const glow = danger ? "var(--danger-glow)" : "var(--normal-glow)";

    node.querySelector(`.${prefix}-value`).textContent = score.toFixed(3);

    const bar = node.querySelector(`.${prefix}-bar`);
    bar.style.width = `${score * 100}%`;
    bar.style.background = `linear-gradient(90deg, ${color}, rgba(255, 255, 255, 0.9))`;
    bar.style.boxShadow = `0 0 12px ${glow}`;
}

function getFilteredResults() {
    if (!currentData || !Array.isArray(currentData.results)) {
        return [];
    }

    const query = els.searchInput.value.trim().toLowerCase();

    return [...currentData.results]
        .sort((a, b) => b.ensemble_score - a.ensemble_score)
        .filter((item) => {
            if (activeFilter === "watch" && item.ensemble_score < 0.3) {
                return false;
            }

            if (activeFilter === "alerts" && item.ensemble_score < 0.5) {
                return false;
            }

            if (!query) {
                return true;
            }

            return item.coin.toLowerCase().includes(query) || item.ticker.toLowerCase().includes(query);
        });
}

function getRiskMeta(score) {
    if (score >= 0.7) {
        return {
            state: "alert",
            label: "High risk",
            caption: "Strong ensemble agreement on anomalous behavior.",
            color: "var(--danger)",
            gradient: "linear-gradient(90deg, rgba(255, 93, 115, 0.35), var(--danger))",
            glow: "0 0 18px var(--danger-glow)",
        };
    }

    if (score >= 0.5) {
        return {
            state: "alert",
            label: "Warning",
            caption: "Alert threshold crossed and worth immediate review.",
            color: "var(--danger)",
            gradient: "linear-gradient(90deg, rgba(255, 93, 115, 0.25), var(--danger))",
            glow: "0 0 14px var(--danger-glow)",
        };
    }

    if (score >= 0.3) {
        return {
            state: "watch",
            label: "Elevated",
            caption: "Watchlist behavior with mild or mixed model concern.",
            color: "var(--watch)",
            gradient: "linear-gradient(90deg, rgba(248, 184, 78, 0.25), var(--watch))",
            glow: "0 0 14px var(--watch-glow)",
        };
    }

    return {
        state: "normal",
        label: "Normal",
        caption: "Trading activity sits comfortably below risk thresholds.",
        color: "var(--normal)",
        gradient: "linear-gradient(90deg, rgba(37, 211, 138, 0.25), var(--normal))",
        glow: "0 0 14px var(--normal-glow)",
    };
}

function clampScore(value) {
    const numeric = Number(value);
    if (Number.isNaN(numeric)) {
        return 0;
    }
    return Math.min(Math.max(numeric, 0), 1);
}

function formatNumber(value, decimals) {
    const numeric = Number(value);
    if (Number.isNaN(numeric)) {
        return "--";
    }

    return numeric.toLocaleString("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
    });
}

function formatSignedPercent(value) {
    const numeric = Number(value);
    if (Number.isNaN(numeric)) {
        return "--";
    }

    const prefix = numeric >= 0 ? "+" : "";
    return `${prefix}${numeric.toFixed(2)}%`;
}

document.addEventListener("DOMContentLoaded", init);
