document.addEventListener("DOMContentLoaded", function () {
    // ---------- Tanggal & Sidebar ----------
    const dateElement = document.getElementById("currentDate");
    if (dateElement) {
        dateElement.textContent = new Date().toLocaleDateString("id-ID", {
            day: "numeric", month: "long", year: "numeric"
        });
    }

    const appContainer = document.getElementById("appContainer");
    const sidebarToggle = document.getElementById("sidebarToggle");
    if (appContainer && sidebarToggle) {
        const saved = localStorage.getItem("truckscanSidebarCollapsed");
        if (window.innerWidth > 750 && saved === "true") appContainer.classList.add("sidebar-collapsed");
        sidebarToggle.addEventListener("click", function () {
            appContainer.classList.toggle("sidebar-collapsed");
            const c = appContainer.classList.contains("sidebar-collapsed");
            localStorage.setItem("truckscanSidebarCollapsed", c);
            sidebarToggle.setAttribute("aria-label", c ? "Tutup sidebar" : "Buka sidebar");
        });
    }

    // ---------- Kontainer Kamera Penuh 16:9 ----------
    const cameraContainer = document.querySelector(".camera-container");
    const cameraPlaceholder = document.querySelector(".camera-placeholder");
    const cameraStatus = document.querySelector(".camera-status");
    const detectionEmpty = document.querySelector(".detection-empty");
    const platePreviewText = document.querySelector(".plate-preview strong");
    const descTitle = document.querySelector(".detection-description strong");
    const descText = document.querySelector(".detection-description p");
    const descBox = document.querySelector(".detection-description");
    const btnConfirm = document.querySelector(".btn-confirm");
    const btnRetry = document.querySelector(".btn-retry");

    if (cameraContainer) {
        cameraContainer.style.position = "relative";
        cameraContainer.style.width = "100%";
        cameraContainer.style.aspectRatio = "16 / 9";
        cameraContainer.style.minHeight = "420px";
        cameraContainer.style.maxHeight = "640px";
        cameraContainer.style.padding = "0";
        cameraContainer.style.overflow = "hidden";
        cameraContainer.style.display = "flex";
        cameraContainer.style.justifyContent = "center";
        cameraContainer.style.alignItems = "center";
    }

    let liveImg = document.getElementById("liveCameraFeed");
    if (cameraContainer && !liveImg) {
        liveImg = document.createElement("img");
        liveImg.id = "liveCameraFeed";
        liveImg.alt = "Live Camera ANPR";
        cameraContainer.insertBefore(liveImg, cameraContainer.firstChild);
    }
    if (liveImg) {
        liveImg.style.cssText = [
            "display: none",
            "position: absolute",
            "inset: 0",
            "width: 100%",
            "height: 100%",
            "object-fit: contain",
            "background: #0f172a",
            "z-index: 2"
        ].join(";");
    }

    // ---------- Panel Verifikasi Manual ----------
    let manualInput = null, manualBtn = null, manualMsg = null, userEdited = false;
    if (descBox && !document.getElementById("manualPanel")) {
        const panel = document.createElement("div");
        panel.id = "manualPanel";
        panel.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:10px;";
        panel.innerHTML =
            '<input id="manualPlate" type="text" maxlength="12" autocomplete="off" ' +
            'placeholder="Ketik plat: AG 3603 VAG" ' +
            'style="padding:8px 12px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;' +
            'font-weight:600;letter-spacing:1px;text-transform:uppercase;min-width:190px;">' +
            '<button id="btnManual" type="button" disabled ' +
            'style="padding:8px 14px;border:0;border-radius:8px;background:#2563eb;color:#fff;' +
            'font-size:12px;font-weight:600;cursor:pointer;">Verifikasi &amp; Buka Palang</button>' +
            '<span id="manualMsg" style="font-size:12px;color:#64748b;"></span>';
        descBox.appendChild(panel);
        manualInput = panel.querySelector("#manualPlate");
        manualBtn = panel.querySelector("#btnManual");
        manualMsg = panel.querySelector("#manualMsg");
        manualInput.addEventListener("input", function () {
            userEdited = true;
            manualInput.value = manualInput.value.toUpperCase();
        });
        manualBtn.addEventListener("click", async function () {
            const plat = manualInput.value.trim();
            if (!plat) { manualMsg.textContent = "Isi plat nomor dulu."; return; }
            manualBtn.disabled = true;
            manualMsg.textContent = "Memproses...";
            try {
                const r = await fetch("/api/verifikasi-manual", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ plat_nomor: plat })
                });
                const j = await r.json();
                manualMsg.textContent = j.ok ? "Berhasil: " + j.pesan : (j.pesan || "Gagal");
                if (j.ok) {
                    userEdited = false;
                    refreshDashboardStats();
                }
            } catch (e) {
                manualMsg.textContent = "Gagal menghubungi server lokal.";
            }
            startLoop();
        });
    }

    // ---------- Stream Kamera Lokal ----------
    let isStreamShown = false;
    function startStream() {
        if (!liveImg) return;
        liveImg.src = "/video_feed?t=" + Date.now();
        liveImg.style.display = "block";
        if (cameraPlaceholder) cameraPlaceholder.style.display = "none";
        isStreamShown = true;
    }
    function stopStream() {
        if (!liveImg) return;
        liveImg.removeAttribute("src");
        liveImg.style.display = "none";
        if (cameraPlaceholder) cameraPlaceholder.style.display = "flex";
        isStreamShown = false;
    }
    if (liveImg) {
        liveImg.addEventListener("error", function () {
            if (!isStreamShown) return;
            setTimeout(function () {
                if (isStreamShown) liveImg.src = "/video_feed?t=" + Date.now();
            }, 500);
        });
    }

    // ---------- Update Statistik & Tabel Riwayat ----------
    async function refreshDashboardStats() {
        try {
            const res = await fetch("/api/dashboard-stats", { cache: "no-store" });
            if (!res.ok) return;
            const st = await res.json();

            const statNumbers = document.querySelectorAll(".statistics .stat-card .stat-info h2");
            if (statNumbers.length >= 3) {
                statNumbers[0].textContent = st.jumlah_masuk_hari_ini;
                statNumbers[1].textContent = st.total_kendaraan;
                statNumbers[2].textContent = st.jumlah_masuk_bulan_ini;
            }

            const tbody = document.querySelector(".history-section tbody");
            if (tbody && Array.isArray(st.riwayat_terbaru)) {
                if (!st.riwayat_terbaru.length) {
                    tbody.innerHTML = '<tr><td colspan="5" class="empty-data"><i class="bi bi-inbox"></i><p>Belum ada data kendaraan masuk.</p></td></tr>';
                } else {
                    tbody.innerHTML = st.riwayat_terbaru.map((item, idx) => `
                        <tr>
                            <td>${idx + 1}</td>
                            <td><span class="plate-number">${item.plat_nomor}</span></td>
                            <td>${item.tanggal_masuk}</td>
                            <td>${item.jam_masuk}</td>
                            <td><span class="status-badge"><i class="bi bi-check-circle-fill"></i> Masuk</span></td>
                        </tr>
                    `).join("");
                }
            }
        } catch (e) { /* abaikan */ }
    }

    // ---------- Polling Status ----------
    let polling = false;
    let lastState = "idle";

    async function pollAnprStatus() {
        if (polling) return;
        polling = true;
        try {
            const res = await fetch("/api/anpr-status", { cache: "no-store" });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();

            if (cameraStatus) {
                cameraStatus.innerHTML = '<span class="status-dot"></span> ' + data.status_text;
            }
            if (liveImg) {
                if (data.camera_active && !isStreamShown) startStream();
                else if (!data.camera_active && isStreamShown) stopStream();
            }

            if (platePreviewText) platePreviewText.textContent = data.plat_nomor || "---";
            if (descTitle) descTitle.textContent = data.judul_hasil || "Menunggu hasil pembacaan";
            if (descText) descText.textContent = data.deskripsi_hasil || "";

            if (detectionEmpty) {
                if (data.status_mode === "detected") detectionEmpty.textContent = "Terdaftar & Tercatat";
                else if (data.status_mode === "unregistered") detectionEmpty.textContent = "Belum Terdaftar";
                else if (data.status_mode === "scanning") detectionEmpty.textContent = "Kamera Aktif Memindai...";
                else detectionEmpty.textContent = "Belum ada deteksi";
            }

            const canVerify = (data.state === "scanning" || data.state === "confirm");
            if (manualInput && manualBtn) {
                manualBtn.disabled = !canVerify;
                if (!canVerify) userEdited = false;
                if (canVerify && !userEdited && document.activeElement !== manualInput &&
                    data.plat_nomor && data.plat_nomor !== "---") {
                    manualInput.value = data.plat_nomor;
                }
                if (!canVerify && document.activeElement !== manualInput) manualInput.value = "";
            }
            if (btnConfirm) {
                btnConfirm.disabled = !(data.status_mode === "unregistered" && data.plat_nomor && data.plat_nomor !== "---");
            }
            if (btnRetry) btnRetry.disabled = (data.status_mode === "idle");

            if (lastState !== "open" && data.state === "open") {
                refreshDashboardStats();
            }
            lastState = data.state || "idle";
        } catch (err) {
            if (cameraStatus) cameraStatus.innerHTML = '<span class="status-dot"></span> Menghubungkan ke engine...';
        } finally {
            polling = false;
        }
    }

    let loopId = 0;
    function startLoop() {
        const id = ++loopId;
        (async function run() {
            while (id === loopId) {
                await pollAnprStatus();
                await new Promise(function (r) { setTimeout(r, 350); });
            }
        })();
    }

    if (btnConfirm) {
        btnConfirm.addEventListener("click", async function () {
            const plat = platePreviewText ? platePreviewText.textContent.trim() : "";
            if (!plat || plat === "---") return;
            btnConfirm.disabled = true;
            try {
                await fetch("/api/konfirmasi-masuk", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ plat_nomor: plat })
                });
                refreshDashboardStats();
            } catch (e) { /* abaikan */ }
            startLoop();
        });
    }

    if (btnRetry) {
        btnRetry.addEventListener("click", async function () {
            userEdited = false;
            try { await fetch("/api/deteksi-ulang", { method: "POST" }); } catch (e) { /* abaikan */ }
            startLoop();
        });
    }

    startLoop();
    refreshDashboardStats();
});
