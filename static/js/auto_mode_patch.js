(function () {
  function hideManualControls() {
    document.querySelectorAll("button, a.btn, input[type='submit']").forEach((el) => {
      const txt = (el.textContent || el.value || "").toLowerCase();
      if (
        txt.includes("verifikasi & buka palang") ||
        txt.includes("konfirmasi masuk") ||
        txt.includes("deteksi ulang")
      ) {
        el.style.display = "none";
      }
    });
    document.querySelectorAll("input[type='text']").forEach((inp) => {
      const ph = (inp.placeholder || "").toLowerCase();
      if (ph.includes("ketik plat") || ph.includes("ag ")) {
        inp.style.display = "none";
      }
    });
  }

  function injectButtons() {
    if (document.getElementById("btn-export-csv-today")) return;
    const links = Array.from(document.querySelectorAll("a, button, span, h2, h3, h4"));
    let anchor = links.find((el) => (el.textContent || "").trim().startsWith("Lihat Semua"));
    if (!anchor) {
      anchor = links.find((el) => (el.textContent || "").trim() === "Riwayat Kendaraan Masuk");
    }
    if (!anchor || !anchor.parentElement) return;

    const wrap = document.createElement("div");
    wrap.style.cssText = "display:inline-flex;gap:8px;align-items:center;flex-wrap:wrap;margin-left:auto;";

    const btnCsv = document.createElement("a");
    btnCsv.id = "btn-export-csv-today";
    btnCsv.href = "/api/export-csv";
    btnCsv.setAttribute("download", "");
    btnCsv.textContent = "⬇ Download CSV";
    btnCsv.style.cssText =
      "background:#16a34a;color:#fff;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;text-decoration:none;";

    const btnZip = document.createElement("a");
    btnZip.id = "btn-export-zip-today";
    btnZip.href = "/api/export-bundle";
    btnZip.setAttribute("download", "");
    btnZip.textContent = "📦 CSV + Gambar (ZIP)";
    btnZip.style.cssText =
      "background:#1d4ed8;color:#fff;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;text-decoration:none;";

    const btnServo = document.createElement("button");
    btnServo.type = "button";
    btnServo.textContent = "⚙ Uji Servo 90°";
    btnServo.style.cssText =
      "background:#0f172a;color:#fff;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;border:none;cursor:pointer;";
    btnServo.onclick = async () => {
      btnServo.disabled = true;
      btnServo.textContent = "⏳ Menguji Servo...";
      try {
        await fetch("/api/test-servo", { method: "POST" });
      } catch (e) {}
      setTimeout(() => {
        btnServo.disabled = false;
        btnServo.textContent = "⚙ Uji Servo 90°";
      }, 3000);
    };

    wrap.appendChild(btnCsv);
    wrap.appendChild(btnZip);
    wrap.appendChild(btnServo);

    const parent = anchor.parentElement;
    if (anchor.textContent.trim().startsWith("Lihat Semua")) {
      parent.style.display = "flex";
      parent.style.alignItems = "center";
      parent.style.gap = "10px";
      parent.insertBefore(wrap, anchor);
    } else {
      parent.appendChild(wrap);
    }
  }

  function ensureTableColumns(table) {
    const theadRow = table.querySelector("thead tr");
    if (!theadRow || theadRow.dataset.enhanced === "1") return;
    theadRow.dataset.enhanced = "1";

    const thImg = document.createElement("th");
    thImg.textContent = "Gambar Plat";
    thImg.style.cssText = "padding:12px 16px;text-align:left;font-size:12px;color:#64748b;";

    const thAcc = document.createElement("th");
    thAcc.textContent = "Akurasi";
    thAcc.style.cssText = "padding:12px 16px;text-align:left;font-size:12px;color:#64748b;";

    const lastTh = theadRow.lastElementChild;
    theadRow.insertBefore(thImg, lastTh);
    theadRow.insertBefore(thAcc, lastTh);
  }

  async function refreshHistoryWithImages() {
    try {
      const res = await fetch("/api/dashboard-stats", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const rows = data.riwayat_terbaru || [];

      document.querySelectorAll("table").forEach((table) => {
        const headerTxt = (table.querySelector("thead")?.textContent || "").toLowerCase();
        if (!headerTxt.includes("plat nomor")) return;
        ensureTableColumns(table);
        const tbody = table.querySelector("tbody");
        if (!tbody || rows.length === 0) return;

        tbody.innerHTML = rows
          .map((r, idx) => {
            const imgHtml = r.gambar_url
              ? `<a href="${r.gambar_url}" target="_blank" title="Klik untuk melihat foto asli">
                   <img src="${r.gambar_url}?t=${r.id}" alt="${r.plat_nomor}"
                        style="height:42px;width:110px;object-fit:cover;border-radius:6px;border:1px solid #94a3b8;display:block;" />
                 </a>`
              : `<span style="font-size:11px;color:#94a3b8;">Data Lama</span>`;
            const accVal = r.akurasi > 0 ? `${r.akurasi}%` : "Data Lama";
            const accColor = r.akurasi > 90 ? "#15803d" : "#64748b";
            return `<tr style="border-bottom:1px solid #f1f5f9;">
              <td style="padding:12px 16px;font-size:13px;color:#475569;">${idx + 1}</td>
              <td style="padding:12px 16px;">
                <span style="background:#f1f5f9;border:1px solid #cbd5e1;padding:4px 10px;border-radius:6px;font-weight:700;font-size:13px;color:#0f172a;">
                  ${r.plat_nomor}
                </span>
              </td>
              <td style="padding:12px 16px;font-size:13px;color:#475569;">${r.tanggal_masuk}</td>
              <td style="padding:12px 16px;font-size:13px;color:#475569;">${r.jam_masuk}</td>
              <td style="padding:12px 16px;">${imgHtml}</td>
              <td style="padding:12px 16px;font-size:12px;font-weight:700;color:${accColor};">${accVal}</td>
              <td style="padding:12px 16px;">
                <span style="background:#dcfce7;color:#15803d;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;">
                  ● ${r.status}
                </span>
              </td>
            </tr>`;
          })
          .join("");
      });
    } catch (e) {}
  }

  function init() {
    hideManualControls();
    injectButtons();
    refreshHistoryWithImages();
    setInterval(() => {
      hideManualControls();
      refreshHistoryWithImages();
    }, 1500);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
