# Real-world test corpus

25 photos from Wikimedia Commons, committed so tests never depend on an
external host. They cover a deliberate spread of sizes and shapes: single-group
images, thin strips, widths/heights just past a 256 px group boundary, exact
multiples of 256, typical 1–4 MP photos, camera-sized and 25 MP+ originals, very
tall images, panoramas, odd dimensions, a ≥ 15 MB file, a grayscale image and an
EXIF-rotated image.

- `manifest.json` — one entry per image: stored size, byte size, sha256, source
  page, download URL, author, license, coverage `slot`, and `local_edits`
  (resizing, grayscale conversion, rotation) applied after download.
- `selection.json` — the input to `fetch_corpus.py`: Commons title, slot,
  target width (`null` = full original), optional `grayscale` / `exif_orientation`.
- `fetch_corpus.py` — rebuilds the images and manifest from `selection.json`;
  `--verify` re-downloads and reports any sha256 drift without writing.
- `python/tests/test_corpus_manifest.py` (runs by default) checks integrity,
  coverage and licenses; `pytest -m corpus` runs the end-to-end reorder test.

## Adding an image

1. Add an entry to `selection.json` (permissive license: CC0, public domain or
   CC BY; CC BY-SA only when nothing else fits — at most 3).
2. If it fills a new kind of case, add the slot to `SLOT_COUNTS` in
   `python/tests/test_corpus_manifest.py`.
3. Run `python tests/corpus/fetch_corpus.py` (Commons rate-limits; the script
   waits and retries), then `pytest python/tests/test_corpus_manifest.py`.
4. Regenerate the attribution table below from `manifest.json`.

## Attribution

Each image keeps its original license; see the source page for full terms.
Images marked in `local_edits` were resized, converted to grayscale or rotated
for testing purposes.

| File | Size | Slot | Author | License | Source |
|---|---|---|---|---|---|
| `01-scaeva-pyrastri-dorsal.jpg` | 200×150 | tiny | Mr. Lvíčátko | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Scaeva_pyrastri_dorsal.jpg) |
| `02-macaca-nigra-self-portrait-large.jpg` | 185×256 | tiny | Self-portrait by the depicted Macaca nigra female.  See arti | Public domain | [Commons](https://commons.wikimedia.org/wiki/File:Macaca_nigra_self-portrait_large.jpg) |
| `03-mural-en-santiago-chile-a74178720240526.jpg` | 960×234 | strip | Rjcastillo | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Mural_en_Santiago,_Chile_A74178720240526.jpg) |
| `04-1986-toyota-corolla-levin-1600gt-rear.jpg` | 540×247 | strip | TTTNIS | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:1986_Toyota_Corolla_Levin_1600GT_rear.jpg) |
| `05-eurasian-coot-2026-01-04-03.jpg` | 769×513 | boundary | Alexis Lours | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Eurasian_Coot_2026_01_04_03.jpg) |
| `06-yellow-mongoose-kgalagadi-national-park.jpg` | 513×481 | boundary | Nagarjun | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Yellow_mongoose_-_Kgalagadi_National_Park,_South_Africa.jpg) |
| `07-kruidsbladgentiaan-star-gentian-gentiana.jpg` | 257×386 | boundary | Bouke ten Cate | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Kruidsbladgentiaan_-_star_gentian_-_Gentiana_cruciata.jpg) |
| `08-edgar-brandt-gate-at-casa-de-serralves-0.jpg` | 512×512 | exact | Kent Wang | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Edgar_Brandt_gate_at_Casa_de_Serralves_04.jpg) |
| `09-douro-river-at-pinho-74.jpg` | 1024×768 | exact | Kent Wang | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Douro_river_at_Pinh%C3%A3o_74.jpg) |
| `10-goru-bihu-at-mangaldai.jpg` | 1920×1277 | typical | GPhoto15 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Goru_Bihu_at_Mangaldai.jpg) |
| `11-nehru-and-gandhi-all-india-congress-mumb.jpg` | 1600×1233 | typical | Max Desfor | Public domain | [Commons](https://commons.wikimedia.org/wiki/File:Nehru_and_Gandhi,_All_India_Congress,_Mumbai,_July_6,_1946.jpg) |
| `12-hungarian-parliament-building-2023-9.jpg` | 2560×1440 | typical | Pierre Blaché | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:Hungarian_Parliament_Building_2023-9.jpg) |
| `13-crepuscular-rays-and-fog-in-the-early-mo.jpg` | 1920×1280 | typical | Jakub Hałun | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Crepuscular_rays_and_fog_in_the_early_morning,_Pozowice,_Lesser_Poland_Voivodeship,_20261025_0647_6708.jpg) |
| `14-capela-do-divino-corao-de-jesus-22.jpg` | 1500×2000 | typical | Kent Wang | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Capela_do_Divino_Cora%C3%A7%C3%A3o_de_Jesus_22.jpg) |
| `15-kitt-peak-national-observatory-beneath-s.jpg` | 3840×2564 | camera | DESI Collaboration/DOE/KPNO/NOIRLab/NSF/AURA/L. Tyas | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Kitt_Peak_National_Observatory_Beneath_Star_Trails_(noirlab2512ae).jpg) |
| `16-greece-ktiponissi-dirfys.jpg` | 3840×2510 | camera | Jebulon | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:Greece_Ktiponissi_Dirfys.jpg) |
| `17-bombus-impatiens-on-zinnia-elegans-at-ja.jpg` | 4442×3202 | camera | Wilfredo Rodríguez (Wilfredor) | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:Bombus_impatiens_on_Zinnia_elegans_at_Jardin_botanique_Roger-Van_den_Hende.jpg) |
| `18-barcelona-march-2015-2b.jpg` | 1280×2360 | tall | Alvesgaspar | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:Barcelona_March_2015-2b.jpg) |
| `19-saint-martin-church-in-naucelle-16.jpg` | 960×2639 | tall | Krzysztof Golik | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Saint_Martin_church_in_Naucelle_16.jpg) |
| `20-giffre-river-in-samoens-8.jpg` | 2560×801 | pano | Tournasol7 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Giffre_river_in_Samoens_(8).jpg) |
| `21-chicago-skyline-august-2026-02.jpg` | 3840×656 | pano | NorbertNagel | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Chicago_Skyline_-_August_2026_-_02.jpg) |
| `22-scaly-breasted-munia-on-a-palm-tree-leaf.jpg` | 7464×4976 | huge | Michael Kuhn | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | [Commons](https://commons.wikimedia.org/wiki/File:Scaly-Breasted_Munia_on_a_Palm_Tree_Leaf_(55021760623).jpg) |
| `23-rosa-hybrida-salmon-orange-in-jardin-uni.jpg` | 8256×5504 | huge | Wilfredo Rodríguez (Wilfredor) | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:Rosa_hybrida_salmon-orange_in_Jardin_universitaire_Roger-Van_den_Hende,_Quebec,_Canada.jpg) |
| `24-sunrise-from-grand-canyon-village-8349-5.jpg` | 1001×705 | odd | Grand Canyon NPS | Public domain | [Commons](https://commons.wikimedia.org/wiki/File:Sunrise_from_Grand_Canyon_Village_-_8349_(55121088440).jpg) |
| `25-tremarctos-ornatus-in-jardim-zoolgico-de.jpg` | 5516×4670 | heavy | Wilfredo Rodríguez (Wilfredor) | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) | [Commons](https://commons.wikimedia.org/wiki/File:Tremarctos_ornatus_in_Jardim_Zool%C3%B3gico_de_Curitiba.jpg) |
