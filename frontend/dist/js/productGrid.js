/**
 * frontend/dist/js/productGrid.js
 * Hiển thị lưới sản phẩm Mock Store đánh số thứ tự lớn #1, #2, #3...
 * kèm modal chi tiết + lọc review và thanh gợi ý suggested_brands khi tìm rỗng.
 */

import { formatVND, getProductInfo } from "./apiClient.js";

const CATEGORIES = ["Tất cả", "Tai nghe", "Điện thoại", "Bàn phím", "Giày sneaker", "Áo thun"];

export class ProductGridView {
  constructor(gridEl, filtersEl, countEl, suggestedEl, modalEl, { onCategoryChange, onQuickAdd, onSelectSuggestedBrand }) {
    this.gridEl = gridEl;
    this.filtersEl = filtersEl;
    this.countEl = countEl;
    this.suggestedEl = suggestedEl;
    this.modalEl = modalEl;
    this.onCategoryChange = onCategoryChange;
    this.onQuickAdd = onQuickAdd;
    this.onSelectSuggestedBrand = onSelectSuggestedBrand;
    this.activeCategory = "Tất cả";
    this.items = [];

    this.renderCategories();
  }

  renderCategories() {
    this.filtersEl.innerHTML = CATEGORIES.map((cat) => {
      const active = cat === this.activeCategory;
      const cls = active
        ? "bg-cyan-500 text-slate-950 font-semibold border-cyan-400"
        : "bg-slate-800/80 text-slate-300 border-slate-700 hover:border-cyan-500/50";
      return `<button type="button" data-cat="${cat}" class="cat-pill text-xs px-3 py-1.5 rounded-lg border transition ${cls}">${cat}</button>`;
    }).join("");

    this.filtersEl.querySelectorAll(".cat-pill").forEach((btn) => {
      btn.onclick = () => {
        this.activeCategory = btn.dataset.cat;
        this.renderCategories();
        this.onCategoryChange(this.activeCategory);
      };
    });
  }

  renderProducts(items = [], suggestedBrands = []) {
    this.items = items;
    this.countEl.textContent = `${items.length} sản phẩm`;

    if (suggestedBrands && suggestedBrands.length) {
      this.suggestedEl.classList.remove("hidden");
      this.suggestedEl.innerHTML = `
        <div class="p-3 rounded-xl bg-amber-500/10 border border-amber-500/40 flex items-center gap-2 flex-wrap">
          <span class="text-xs text-amber-300 font-semibold">Gợi ý thương hiệu gần giống (RapidFuzz):</span>
          ${suggestedBrands
            .map(
              (b) =>
                `<button type="button" data-brand="${b}" class="suggested-brand-btn text-xs px-2.5 py-1 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 text-amber-200 border border-amber-400/40">${b}</button>`
            )
            .join("")}
        </div>
      `;
      this.suggestedEl.querySelectorAll(".suggested-brand-btn").forEach((btn) => {
        btn.onclick = () => this.onSelectSuggestedBrand(btn.dataset.brand);
      });
    } else {
      this.suggestedEl.classList.add("hidden");
      this.suggestedEl.innerHTML = "";
    }

    if (!items.length) {
      this.gridEl.innerHTML = `
        <div class="col-span-full text-center py-10 text-slate-400 text-sm border border-dashed border-slate-800 rounded-xl">
          Không tìm thấy sản phẩm nào khớp bộ lọc hiện tại.
        </div>
      `;
      return;
    }

    this.gridEl.innerHTML = items
      .map((p, idx) => {
        const indexNum = idx + 1;
        const mallBadge = p.is_mall
          ? `<span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-rose-500/90 text-white">Mall</span>`
          : "";
        return `
          <article class="group bg-slate-950/80 border border-slate-800 hover:border-cyan-500/50 rounded-xl overflow-hidden flex flex-col transition">
            <div class="relative aspect-[4/3] bg-slate-900 overflow-hidden">
              <img src="${p.thumbnail_url}" alt="${p.name}" loading="lazy" class="w-full h-full object-cover group-hover:scale-105 transition duration-300" />
              <div class="absolute top-2 left-2 w-8 h-8 rounded-lg bg-slate-950/90 border border-cyan-400/70 text-cyan-300 font-mono font-bold text-sm flex items-center justify-center shadow">
                #${indexNum}
              </div>
              <div class="absolute top-2 right-2 flex items-center gap-1">
                ${mallBadge}
                <span class="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-slate-950/80 text-slate-200 border border-slate-700">${p.brand}</span>
              </div>
            </div>

            <div class="p-3.5 flex-1 flex flex-col justify-between gap-2.5">
              <div>
                <h3 class="text-xs font-semibold text-slate-100 line-clamp-2 leading-snug min-h-[34px]">${p.name}</h3>
                <div class="flex items-center justify-between mt-2">
                  <span class="text-sm font-bold text-amber-400">${formatVND(p.price)}</span>
                  <span class="text-[11px] text-slate-400 flex items-center gap-0.5">
                    <i data-lucide="star" class="w-3 h-3 text-amber-400 fill-amber-400"></i>
                    ${Number(p.rating).toFixed(1)}
                  </span>
                </div>
                <div class="flex items-center justify-between text-[11px] text-slate-500 mt-1">
                  <span>${p.location}</span>
                  <span>Kho: ${p.stock}</span>
                </div>
              </div>

              <div class="flex gap-1.5 pt-2 border-t border-slate-800/80">
                <button type="button" data-detail-id="${p.product_id}" class="detail-btn flex-1 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 font-medium transition">
                  Chi tiết
                </button>
                <button type="button" data-add-idx="${idx}" class="quick-add-btn flex-1 py-1.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border border-cyan-500/40 text-xs font-semibold transition">
                  + Giỏ
                </button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
    window.lucide?.createIcons();

    this.gridEl.querySelectorAll(".detail-btn").forEach((btn) => {
      btn.onclick = () => this.openDetailModal(btn.dataset.detailId);
    });
    this.gridEl.querySelectorAll(".quick-add-btn").forEach((btn) => {
      btn.onclick = () => {
        const prod = this.items[Number(btn.dataset.addIdx)];
        if (prod) this.onQuickAdd(prod);
      };
    });
  }

  async openDetailModal(productId) {
    this.modalEl.classList.remove("hidden");
    this.modalEl.classList.add("flex");
    this.modalEl.innerHTML = `<div class="bg-slate-900 border border-slate-800 rounded-2xl p-6 text-sm text-slate-300">Đang tải chi tiết sản phẩm & đánh giá...</div>`;

    try {
      const data = await getProductInfo(productId, "all");
      const p = data.product;
      const stats = data.review_summary_stats || {};
      const reviews = data.reviews || [];

      this.modalEl.innerHTML = `
        <div class="bg-slate-900 border border-slate-800 rounded-2xl max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 shadow-2xl space-y-4">
          <div class="flex items-start justify-between gap-4">
            <div class="flex gap-4">
              <img src="${p.thumbnail_url}" class="w-24 h-24 rounded-xl object-cover border border-slate-800 shrink-0" />
              <div>
                <span class="text-xs font-mono text-cyan-400">${p.product_id} · ${p.brand} · ${p.category}</span>
                <h3 class="text-base font-bold text-white mt-0.5">${p.name}</h3>
                <p class="text-lg font-bold text-amber-400 mt-1">${formatVND(p.price)}</p>
                <p class="text-xs text-slate-400 mt-0.5">Đánh giá: ${p.rating}★ · Nơi bán: ${p.location} · Tồn kho: ${p.stock}</p>
              </div>
            </div>
            <button id="detail-close-btn" class="text-slate-400 hover:text-white p-1">
              <i data-lucide="x" class="w-5 h-5"></i>
            </button>
          </div>

          <div class="bg-slate-950/70 border border-slate-800 rounded-xl p-3 text-xs space-y-1.5">
            <p class="font-semibold text-slate-300">Phân loại có sẵn:</p>
            ${Object.entries(p.variants || {})
              .map(([k, vals]) => `<div><span class="text-slate-400">${k}:</span> <span class="text-cyan-300">${vals.join(", ")}</span></div>`)
              .join("")}
          </div>

          <div class="space-y-2">
            <div class="flex items-center justify-between">
              <h4 class="text-sm font-semibold text-white">Đánh giá người mua (${reviews.length})</h4>
              <div class="flex gap-2 text-xs">
                <span class="text-emerald-400">Tích cực: ${stats.positive || 0}</span>
                <span class="text-rose-400">Tiêu cực: ${stats.negative || 0}</span>
              </div>
            </div>
            <div class="space-y-2 max-h-56 overflow-y-auto">
              ${reviews
                .map(
                  (rv) => `
                    <div class="p-3 rounded-xl bg-slate-950/70 border border-slate-800 text-xs">
                      <div class="flex items-center justify-between mb-1">
                        <span class="font-semibold text-slate-200">${rv.author}</span>
                        <span class="text-amber-400">${rv.rating}★</span>
                      </div>
                      <p class="text-slate-300">${rv.comment}</p>
                    </div>
                  `
                )
                .join("")}
            </div>
          </div>
        </div>
      `;
      window.lucide?.createIcons();
      this.modalEl.querySelector("#detail-close-btn").onclick = () => {
        this.modalEl.classList.add("hidden");
        this.modalEl.classList.remove("flex");
      };
    } catch (err) {
      this.modalEl.innerHTML = `<div class="bg-slate-900 border border-rose-500/40 rounded-2xl p-6 text-sm text-rose-300">Lỗi: ${err.message}</div>`;
    }
  }
}
