# christmas-tree-qr

Gotik temalı, 3D baskıya hazır bir yılbaşı ağacı. Yandan bakınca süslü bir çam ağacı, tam tepeden bakınca okunabilir bir QR kod.

![önizleme](preview.png)

## Web görüntüleyici
`index.html` modeli (`tree.glb`) Three.js ile gösterir:
- Fareyle / parmakla döndür, yakınlaştır
- Sağ alttaki **"QR'ı göster"** butonu kamerayı animasyonla tam tepeye taşır; QR telefonla okunabilir hale gelir
- Tekrar basınca 3D görünüme döner

Yerelde denemek için: `python3 -m http.server` → `http://localhost:8000`

GitHub Pages: Settings → Pages → Branch: `main` / root.

## Baskı dosyaları (`print/`)
- `christmas_tree_qr_cok_renk.3mf` — 5 renk (siyah, kırmızı, gümüş, beyaz, kahverengi)
- `christmas_tree_qr_tek_parca.stl` — tek renk
- Ölçü: 140 × 140 mm taban, ~113 mm yükseklik
- En alt dalların ve sarkan topların altına ağaç (tree) destek gerekir
- QR, yaklaşık 30–55 cm yükseklikten tam tepeden bakınca okunur

Three.js MIT lisanslıdır (`lib/THREE_LICENSE`).
