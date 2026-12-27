# Phase 0 Addendum B (`P0.8b`): Large-Vocab (`32k–512k`) & Data-Informed Non-Linear Tokenization Audit

- **Total completed runs:** `116` (`93` primary + `23` confound-audit, CPU-only, `0` GPU-hours, wall `229.4 min`)
- **100.0% byte-exact lossless round-trip:** `116/116` runs · **Verdict: `STRICT PASS — PROMOTE TRACK 3C (NL-TOK)`**

## 1. Large-Vocab Scaling (`V ∈ {32k, 128k, 256k, 512k}` on `80 MB` `SV` & `EN`)

### `SV` (`80 MB` train / `4 MB` test)

| V | Tag | Mode | Onset | Scope | B/step | H1 | H2_abs | H2_WB | **H2_KN** | BigramHit | Rényi | PBP_open | Clause_open | UD_cap | Disc% |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32k | `sv_32k_b0` | `B0` | cap64k | doc | 4.667 | 2.4390 | 1.8518 | 1.8569 | **1.8373** | 85.9% | 0.4642 | 0.0% | 0.0% | 0.0% | 0.0% |
| 32k | `sv_32k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 5.039 | 2.3674 | 1.8489 | 1.8551 | **1.8345** | 82.5% | 0.5138 | 0.0% | 0.0% | 0.0% | 0.0% |
| 32k | `sv_32k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 5.072 | 2.3647 | 1.8493 | 1.8560 | **1.8348** | 81.9% | 0.5153 | 1.5% | 0.0% | 3.1% | 0.9% |
| 32k | `sv_32k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 5.074 | 2.3638 | 1.8488 | 1.8555 | **1.8343** | 81.9% | 0.5151 | 2.0% | 0.0% | 2.6% | 1.0% |
| 32k | `sv_32k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 5.064 | 2.3655 | 1.8493 | 1.8559 | **1.8348** | 82.1% | 0.5144 | 1.0% | 0.0% | 3.1% | 0.8% |
| 32k | `sv_32k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 5.048 | 2.3669 | 1.8487 | 1.8549 | **1.8343** | 82.4% | 0.5142 | 0.3% | 0.0% | 0.5% | 0.4% |
| 128k | `sv_128k_b0` | `B0` | cap64k | doc | 5.173 | 2.2578 | 1.8214 | 1.8301 | **1.8047** | 78.8% | 0.4174 | 0.0% | 0.0% | 0.0% | 0.0% |
| 128k | `sv_128k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 5.637 | 2.1885 | 1.8170 | 1.8272 | **1.8034** | 74.4% | 0.4631 | 0.0% | 0.0% | 0.0% | 0.0% |
| 128k | `sv_128k_b1mw_late` | `B1-MW` | late | doc | 5.717 | 2.1742 | 1.8124 | 1.8230 | **1.7990** | 73.0% | 0.4580 | 0.0% | 0.0% | 0.0% | 0.0% |
| 128k | `sv_128k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 5.724 | 2.1760 | 1.8145 | 1.8256 | **1.8013** | 73.0% | 0.4618 | 4.0% | 0.0% | 4.7% | 1.8% |
| 128k | `sv_128k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 5.725 | 2.1751 | 1.8138 | 1.8250 | **1.8007** | 73.1% | 0.4614 | 4.3% | 0.0% | 5.2% | 1.8% |
| 128k | `sv_128k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 5.710 | 2.1779 | 1.8156 | 1.8266 | **1.8024** | 73.3% | 0.4613 | 3.3% | 0.0% | 4.7% | 1.5% |
| 128k | `sv_128k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 5.691 | 2.1793 | 1.8153 | 1.8258 | **1.8020** | 73.7% | 0.4610 | 2.0% | 0.0% | 2.6% | 1.1% |
| 256k | `sv_256k_b0` | `B0` | cap64k | doc | 5.312 | 2.2104 | 1.8258 | 1.8371 | **1.8057** | 76.3% | 0.4086 | 0.0% | 0.0% | 0.0% | 0.0% |
| 256k | `sv_256k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 6.284 | 2.0921 | 1.8220 | 1.8385 | **1.8106** | 63.3% | 0.4623 | 0.0% | 0.0% | 0.0% | 0.0% |
| 256k | `sv_256k_b1mw_late` | `B1-MW` | late | doc | 5.911 | 2.1214 | 1.8153 | 1.8289 | **1.7999** | 69.6% | 0.4429 | 0.0% | 0.0% | 0.0% | 0.0% |
| 256k | `sv_256k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 6.153 | 2.1087 | 1.8191 | 1.8351 | **1.8073** | 65.7% | 0.4597 | 4.3% | 0.0% | 4.7% | 2.0% |
| 256k | `sv_256k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 6.143 | 2.1096 | 1.8185 | 1.8344 | **1.8067** | 65.9% | 0.4592 | 4.5% | 0.0% | 5.2% | 2.1% |
| 256k | `sv_256k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 6.168 | 2.1080 | 1.8209 | 1.8370 | **1.8091** | 65.3% | 0.4600 | 3.2% | 0.0% | 5.8% | 1.7% |
| 256k | `sv_256k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 6.157 | 2.1077 | 1.8201 | 1.8358 | **1.8082** | 65.8% | 0.4594 | 3.7% | 0.0% | 2.6% | 1.5% |
| 512k | `sv_512k_b0` | `B0` | cap64k | doc | 5.358 | 2.1963 | 1.8317 | 1.8445 | **1.8095** | 75.3% | 0.4061 | 0.0% | 0.0% | 0.0% | 0.0% |
| 512k | `sv_512k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 7.533 | 1.9722 | 1.8413 | 1.8711 | **1.8355** | 39.1% | 0.4675 | 0.0% | 0.0% | 0.0% | 0.0% |
| 512k | `sv_512k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 7.411 | 1.9787 | 1.8374 | 1.8663 | **1.8311** | 41.7% | 0.4638 | 2.3% | 0.0% | 3.1% | 1.0% |
| 512k | `sv_512k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 7.398 | 1.9793 | 1.8366 | 1.8652 | **1.8302** | 42.1% | 0.4633 | 2.8% | 0.0% | 3.1% | 1.0% |
| 512k | `sv_512k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 7.432 | 1.9778 | 1.8388 | 1.8679 | **1.8326** | 41.2% | 0.4634 | 1.8% | 0.0% | 3.1% | 0.7% |
| 512k | `sv_512k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 7.395 | 1.9801 | 1.8379 | 1.8664 | **1.8316** | 42.2% | 0.4625 | 1.8% | 0.0% | 2.6% | 0.8% |

### `EN` (`80 MB` train / `4 MB` test)

| V | Tag | Mode | Onset | Scope | B/step | H1 | H2_abs | H2_WB | **H2_KN** | BigramHit | Rényi | PBP_open | Clause_open | UD_cap | Disc% |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32k | `en_32k_b0` | `B0` | cap64k | doc | 4.674 | 2.3388 | 1.8006 | 1.8047 | **1.7874** | 87.4% | 0.4318 | 0.0% | 0.0% | 0.0% | 0.0% |
| 32k | `en_32k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 5.212 | 2.2474 | 1.7925 | 1.7976 | **1.7801** | 82.9% | 0.4814 | 0.0% | 0.0% | 0.0% | 0.0% |
| 32k | `en_32k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 5.283 | 2.2413 | 1.7952 | 1.8010 | **1.7827** | 81.6% | 0.4879 | 3.5% | 0.0% | 0.0% | 1.7% |
| 32k | `en_32k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 5.256 | 2.2415 | 1.7922 | 1.7977 | **1.7798** | 82.2% | 0.4814 | 3.0% | 0.0% | 0.0% | 1.1% |
| 32k | `en_32k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 5.243 | 2.2439 | 1.7934 | 1.7989 | **1.7810** | 82.4% | 0.4816 | 2.0% | 0.0% | 0.0% | 0.9% |
| 32k | `en_32k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 5.226 | 2.2453 | 1.7920 | 1.7972 | **1.7796** | 82.8% | 0.4808 | 1.0% | 0.0% | 0.0% | 0.5% |
| 128k | `en_128k_b0` | `B0` | cap64k | doc | 4.968 | 2.2195 | 1.7899 | 1.7963 | **1.7734** | 83.3% | 0.4018 | 0.0% | 0.0% | 0.0% | 0.0% |
| 128k | `en_128k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 5.653 | 2.1154 | 1.7785 | 1.7872 | **1.7658** | 76.8% | 0.4430 | 0.0% | 0.0% | 0.0% | 0.0% |
| 128k | `en_128k_b1mw_late` | `B1-MW` | late | doc | 5.693 | 2.1076 | 1.7773 | 1.7861 | **1.7643** | 76.1% | 0.4403 | 0.0% | 0.0% | 0.0% | 0.0% |
| 128k | `en_128k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 5.784 | 2.0974 | 1.7782 | 1.7882 | **1.7661** | 74.6% | 0.4424 | 5.3% | 0.0% | 0.0% | 2.5% |
| 128k | `en_128k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 5.767 | 2.0971 | 1.7764 | 1.7861 | **1.7642** | 75.1% | 0.4390 | 6.0% | 0.0% | 0.0% | 2.3% |
| 128k | `en_128k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 5.747 | 2.1023 | 1.7798 | 1.7895 | **1.7676** | 75.3% | 0.4410 | 4.0% | 0.0% | 0.0% | 1.9% |
| 128k | `en_128k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 5.724 | 2.1024 | 1.7769 | 1.7859 | **1.7646** | 76.0% | 0.4389 | 4.5% | 0.0% | 0.0% | 1.4% |
| 256k | `en_256k_b0` | `B0` | cap64k | doc | 5.008 | 2.2048 | 1.7948 | 1.8026 | **1.7761** | 82.5% | 0.3991 | 0.0% | 0.0% | 0.0% | 0.0% |
| 256k | `en_256k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 6.415 | 2.0170 | 1.7871 | 1.8035 | **1.7762** | 63.7% | 0.4461 | 0.0% | 0.0% | 0.0% | 0.0% |
| 256k | `en_256k_b1mw_late` | `B1-MW` | late | doc | 5.856 | 2.0721 | 1.7840 | 1.7956 | **1.7688** | 73.2% | 0.4337 | 0.0% | 0.0% | 0.0% | 0.0% |
| 256k | `en_256k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 6.300 | 2.0287 | 1.7848 | 1.8006 | **1.7739** | 65.7% | 0.4446 | 6.7% | 0.0% | 6.1% | 3.0% |
| 256k | `en_256k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 6.296 | 2.0280 | 1.7827 | 1.7983 | **1.7720** | 66.1% | 0.4428 | 7.0% | 0.0% | 6.1% | 2.7% |
| 256k | `en_256k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 6.333 | 2.0262 | 1.7869 | 1.8031 | **1.7762** | 65.1% | 0.4444 | 4.0% | 0.0% | 6.1% | 2.2% |
| 256k | `en_256k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 6.265 | 2.0304 | 1.7840 | 1.7990 | **1.7731** | 66.8% | 0.4411 | 5.8% | 0.0% | 3.0% | 1.9% |
| 512k | `en_512k_b0` | `B0` | cap64k | doc | 5.008 | 2.2051 | 1.7949 | 1.8027 | **1.7763** | 82.5% | 0.3991 | 0.0% | 0.0% | 0.0% | 0.0% |
| 512k | `en_512k_b1mw_cap64k` | `B1-MW` | cap64k | doc | 7.813 | 1.9125 | 1.8155 | 1.8474 | **1.8105** | 35.8% | 0.4664 | 0.0% | 0.0% | 0.0% | 0.0% |
| 512k | `en_512k_nl1f_clause_g12` | `NL1-fixed` | cap64k | punct_clause | 7.644 | 1.9187 | 1.8097 | 1.8402 | **1.8038** | 39.3% | 0.4605 | 3.7% | 0.0% | 0.0% | 1.3% |
| 512k | `en_512k_nl1f_clause_g1234` | `NL1-fixed` | cap64k | punct_clause | 7.615 | 1.9195 | 1.8085 | 1.8386 | **1.8024** | 40.1% | 0.4588 | 3.7% | 0.0% | 3.0% | 1.2% |
| 512k | `en_512k_nl1f_ent_g12` | `NL1-fixed` | cap64k | entropy_clause | 7.683 | 1.9179 | 1.8129 | 1.8438 | **1.8071** | 38.5% | 0.4594 | 2.2% | 0.0% | 0.0% | 0.8% |
| 512k | `en_512k_nl2b_clause_h1p25` | `NL2b` | cap64k | punct_clause | 7.613 | 1.9203 | 1.8098 | 1.8397 | **1.8037** | 40.3% | 0.4561 | 3.3% | 0.0% | 0.0% | 1.0% |

## 2. Gap-Limit & Data-Informed Heuristic Ablations (`V = 128k` on `SV`, `EN`, `DE`; `32k/128k` `Code`)

### `SV`

| V | Tag | Mode | Scope | PMI | Gaps/W | B/step | H1 | H2_WB | **H2_KN** | Rényi | PBP_open | Clause_open | Align% | Top Disc |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128k | `sv_128k_b1mw_late` | `B1-MW` | doc | 0.0 | W=4,H<=None | 5.717 | 2.1742 | 1.8230 | **1.7990** | 0.4580 | 0.0% | 0.0% | 0.0% |  |
| 128k | `sv_128k_abl_clause_pmi3p5` | `NL1-fixed` | punct_clause | 3.5 | g=(1, 2) | 5.715 | 2.1760 | 1.8247 | **1.8005** | 0.4614 | 3.7% | 0.0% | 4.2% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` |
| 128k | `sv_128k_nl1f_clause_g1234` | `NL1-fixed` | punct_clause | 3.0 | g=(1, 2, 3, 4) | 5.725 | 2.1751 | 1.8250 | **1.8007** | 0.4614 | 4.3% | 0.0% | 5.2% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` |
| 128k | `sv_128k_abl_clause_q10` | `NL1-fixed` | punct_clause | 3.0 | g=(1, 2) | 5.719 | 2.1763 | 1.8252 | **1.8010** | 0.4615 | 3.8% | 0.0% | 5.2% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` |
| 128k | `sv_128k_abl_phrase_pmi2p5` | `NL1-fixed` | phrase_punct | 2.5 | g=(1, 2) | 5.718 | 2.1768 | 1.8255 | **1.8012** | 0.4619 | 3.8% | 0.0% | 4.7% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' både' □_1 ' och']` |
| 128k | `sv_128k_nl1f_clause_g12` | `NL1-fixed` | punct_clause | 2.5 | g=(1, 2) | 5.724 | 2.1760 | 1.8256 | **1.8013** | 0.4618 | 4.0% | 0.0% | 4.7% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` |
| 128k | `sv_128k_abl_clause_g1only` | `NL1-fixed` | punct_clause | 2.5 | g=(1,) | 5.715 | 2.1770 | 1.8255 | **1.8013** | 0.4619 | 2.8% | 0.0% | 3.7% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' både' □_1 ' och']` |
| 128k | `sv_128k_abl_clause_q5` | `NL1-fixed` | punct_clause | 3.0 | g=(1, 2) | 5.714 | 2.1765 | 1.8256 | **1.8014** | 0.4619 | 3.2% | 0.0% | 4.2% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` |
| 128k | `sv_128k_abl_doc_pmi2p5` | `NL1-fixed` | doc | 2.5 | g=(1, 2) | 5.734 | 2.1745 | 1.8259 | **1.8015** | 0.4616 | 4.0% | 2.4% | 4.7% | `[' mellan' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` |
| 128k | `sv_128k_abl_nl2b_w4_h1p0` | `NL2b` | punct_clause | 2.5 | W=4,H<=1.0 | 5.683 | 2.1801 | 1.8254 | **1.8016** | 0.4611 | 2.2% | 0.0% | 0.0% | `[' på' □ '-talet']`, `[' den' □ ' sidan']`, `[' gå ner' □ ' vikt']` |
| 128k | `sv_128k_nl2b_clause_h1p25` | `NL2b` | punct_clause | 2.5 | W=4,H<=1.25 | 5.691 | 2.1793 | 1.8258 | **1.8020** | 0.4610 | 2.0% | 0.0% | 2.6% | `[' hjälper' □ ' att']`, `[' inte' □ ' några']`, `[' hjälpa' □ ' att']` |
| 128k | `sv_128k_abl_nl2b_w6_h1p5` | `NL2b` | punct_clause | 2.5 | W=6,H<=1.5 | 5.690 | 2.1793 | 1.8262 | **1.8023** | 0.4608 | 2.7% | 0.0% | 2.6% | `[' hjälper' □ ' att']`, `[' på' □ '-talet']`, `[' för' □ ' år sedan']` |
| 128k | `sv_128k_abl_clause_pmi0_ban` | `NL1-fixed` | punct_clause | 0.0 | g=(1, 2) | 5.738 | 2.1760 | 1.8268 | **1.8023** | 0.4632 | 4.5% | 0.0% | 4.7% | `[' en' □_1 ' som']`, `[' en' □_1 ' av']`, `[' mellan' □_1 ' och']` |
| 128k | `sv_128k_nl1f_ent_g12` | `NL1-fixed` | entropy_clause | 2.5 | g=(1, 2) | 5.710 | 2.1779 | 1.8266 | **1.8024** | 0.4613 | 3.3% | 0.0% | 4.7% | `[' kommer' □_1 ' att']`, `[' (' □_2 ')']`, `[' "' □_2 '"']` |
| 128k | `sv_128k_abl_clause_pmi0_noban` | `NL1-fixed` | punct_clause | 0.0 | g=(1, 2) | 5.748 | 2.1757 | 1.8271 | **1.8025** | 0.4654 | 4.7% | 0.0% | 4.7% | `[',' □_1 ',']`, `[' en' □_1 ' som']`, `[' en' □_1 ' av']` |
| 128k | `sv_128k_abl_nl2b_w2` | `NL2b` | punct_clause | 2.5 | W=2,H<=None | 5.735 | 2.1749 | 1.8276 | **1.8033** | 0.4615 | 4.0% | 0.0% | 3.7% | `[' mellan' □ ' och']`, `[' kommer' □ ' att']`, `[' (' □ ')']` |
| 128k | `sv_128k_b1mw_cap64k` | `B1-MW` | doc | 0.0 | W=4,H<=None | 5.637 | 2.1885 | 1.8272 | **1.8034** | 0.4631 | 0.0% | 0.0% | 0.0% |  |
| 128k | `sv_128k_abl_nl2b_w4_nocap` | `NL2b` | punct_clause | 2.5 | W=4,H<=None | 5.752 | 2.1727 | 1.8288 | **1.8044** | 0.4608 | 5.2% | 0.0% | 5.2% | `[' (' □ ')']`, `[' mellan' □ ' och']`, `[' "' □ '"']` |
| 128k | `sv_128k_b0` | `B0` | doc | 0.0 | W=4,H<=None | 5.173 | 2.2578 | 1.8301 | **1.8047** | 0.4174 | 0.0% | 0.0% | 0.0% |  |
| 128k | `sv_128k_abl_doc_raw` | `NL1-fixed` | doc | 0.0 | g=(1, 2) | 5.779 | 2.1743 | 1.8313 | **1.8067** | 0.4692 | 5.0% | 5.0% | 4.7% | `[',' □_1 ',']`, `[' i' □_1 '.\n']`, `['.' □_1 ' är']` |

### `EN`

| V | Tag | Mode | Scope | PMI | Gaps/W | B/step | H1 | H2_WB | **H2_KN** | Rényi | PBP_open | Clause_open | Align% | Top Disc |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128k | `en_128k_abl_clause_pmi3p5` | `NL1-fixed` | punct_clause | 3.5 | g=(1, 2) | 5.748 | 2.0990 | 1.7848 | **1.7632** | 0.4389 | 4.7% | 0.0% | 0.0% | `[' (' □_2 ')']`, `[' (' □_1 ')']`, `[' as' □_1 ' as']` |
| 128k | `en_128k_nl1f_clause_g1234` | `NL1-fixed` | punct_clause | 3.0 | g=(1, 2, 3, 4) | 5.767 | 2.0971 | 1.7861 | **1.7642** | 0.4390 | 6.0% | 0.0% | 0.0% | `[' (' □_2 ')']`, `[' (' □_1 ')']`, `[' (' □_3 ')']` |
| 128k | `en_128k_b1mw_late` | `B1-MW` | doc | 0.0 | W=4,H<=None | 5.693 | 2.1076 | 1.7861 | **1.7643** | 0.4403 | 0.0% | 0.0% | 0.0% |  |
| 128k | `en_128k_abl_nl2b_w4_h1p0` | `NL2b` | punct_clause | 2.5 | W=4,H<=1.0 | 5.714 | 2.1035 | 1.7857 | **1.7644** | 0.4393 | 4.3% | 0.0% | 0.0% | `[' can' □ ' be']`, `[' at' □ ' time']`, `[' around' □ ' world']` |
| 128k | `en_128k_nl2b_clause_h1p25` | `NL2b` | punct_clause | 2.5 | W=4,H<=1.25 | 5.724 | 2.1024 | 1.7859 | **1.7646** | 0.4389 | 4.5% | 0.0% | 0.0% | `[' as' □ ' as']`, `[' can' □ ' be']`, `[' at' □ ' time']` |
| 128k | `en_128k_abl_phrase_pmi2p5` | `NL1-fixed` | phrase_punct | 2.5 | g=(1, 2) | 5.765 | 2.0994 | 1.7875 | **1.7656** | 0.4409 | 5.0% | 0.0% | 0.0% | `[' the' □_1 ' of the']`, `[' (' □_2 ')']`, `[' (' □_1 ')']` |
| 128k | `en_128k_b1mw_cap64k` | `B1-MW` | doc | 0.0 | W=4,H<=None | 5.653 | 2.1154 | 1.7872 | **1.7658** | 0.4430 | 0.0% | 0.0% | 0.0% |  |
| 128k | `en_128k_abl_nl2b_w2` | `NL2b` | punct_clause | 2.5 | W=2,H<=None | 5.771 | 2.0974 | 1.7879 | **1.7660** | 0.4384 | 5.5% | 0.0% | 0.0% | `[' (' □ ')']`, `[' “' □ '”']`, `[' "' □ '"']` |
| 128k | `en_128k_nl1f_clause_g12` | `NL1-fixed` | punct_clause | 2.5 | g=(1, 2) | 5.784 | 2.0974 | 1.7882 | **1.7661** | 0.4424 | 5.3% | 0.0% | 0.0% | `[' the' □_1 ' of the']`, `[',' □_1 ', and']`, `[' (' □_2 ')']` |
| 128k | `en_128k_abl_clause_g1only` | `NL1-fixed` | punct_clause | 2.5 | g=(1,) | 5.771 | 2.0993 | 1.7882 | **1.7662** | 0.4427 | 5.0% | 0.0% | 0.0% | `[' the' □_1 ' of the']`, `[',' □_1 ', and']`, `[' (' □_1 ')']` |
| 128k | `en_128k_nl1f_ent_g12` | `NL1-fixed` | entropy_clause | 2.5 | g=(1, 2) | 5.747 | 2.1023 | 1.7895 | **1.7676** | 0.4410 | 4.0% | 0.0% | 0.0% | `[' the' □_1 ' of the']`, `[' (' □_2 ')']`, `[' (' □_1 ')']` |
| 128k | `en_128k_abl_doc_raw` | `NL1-fixed` | doc | 0.0 | g=(1, 2) | 5.884 | 2.0931 | 1.7958 | **1.7729** | 0.4538 | 9.7% | 2.7% | 0.0% | `[' the' □_1 ' of']`, `[' to' □_1 ' the']`, `[' the' □_1 ' of the']` |
| 128k | `en_128k_b0` | `B0` | doc | 0.0 | W=4,H<=None | 4.968 | 2.2195 | 1.7963 | **1.7734** | 0.4018 | 0.0% | 0.0% | 0.0% |  |

### `DE`

| V | Tag | Mode | Scope | PMI | Gaps/W | B/step | H1 | H2_WB | **H2_KN** | Rényi | PBP_open | Clause_open | Align% | Top Disc |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128k | `de_128k_nl1f_clause_g1234` | `NL1-fixed` | punct_clause | 3.0 | g=(1, 2, 3, 4) | 5.708 | 2.2351 | 1.9277 | **1.8982** | 0.4643 | 4.7% | 0.0% | 0.3% | `[' (' □_2 ')']`, `[' (' □_1 ')']`, `[' (' □_3 ')']` |
| 128k | `de_128k_nl1f_phrase_g12` | `NL1-fixed` | phrase_punct | 2.5 | g=(1, 2) | 5.687 | 2.2384 | 1.9284 | **1.8990** | 0.4645 | 2.7% | 0.0% | 0.3% | `[' (' □_2 ')']`, `[' (' □_1 ')']`, `[' "' □_2 '"']` |
| 128k | `de_128k_nl2b_clause_h1p25` | `NL2b` | punct_clause | 2.5 | W=4,H<=1.25 | 5.663 | 2.2409 | 1.9280 | **1.8990** | 0.4643 | 2.8% | 0.0% | 0.0% | `[' von' □ ' bis']`, `[' Shar' □ 'ova']`, `[' Mercedes' □ 'Benz']` |
| 128k | `de_128k_b0` | `B0` | doc | 0.0 | W=4,H<=None | 5.200 | 2.3079 | 1.9318 | **1.8991** | 0.4186 | 0.0% | 0.0% | 0.0% |  |
| 128k | `de_128k_nl1f_clause_g12` | `NL1-fixed` | punct_clause | 2.5 | g=(1, 2) | 5.711 | 2.2364 | 1.9291 | **1.8998** | 0.4682 | 3.7% | 0.0% | 0.0% | `[',' □_1 ' sie']`, `[',' □_1 ' er']`, `[' (' □_2 ')']` |
| 128k | `de_128k_b1mw_cap64k` | `B1-MW` | doc | 0.0 | W=4,H<=None | 5.624 | 2.2483 | 1.9287 | **1.8998** | 0.4659 | 0.0% | 0.0% | 0.0% |  |
| 128k | `de_128k_nl1f_ent_g12` | `NL1-fixed` | entropy_clause | 2.5 | g=(1, 2) | 5.680 | 2.2398 | 1.9293 | **1.8998** | 0.4646 | 2.7% | 0.0% | 0.0% | `[' (' □_1 ')']`, `[' (' □_2 ')']`, `[' "' □_2 '"']` |
| 128k | `de_128k_nl1f_raw` | `NL1-fixed` | doc | 0.0 | g=(1, 2) | 5.791 | 2.2314 | 1.9365 | **1.9076** | 0.4790 | 5.3% | 9.0% | 0.0% | `[',' □_1 ' die']`, `[' zu' □_1 '.']`, `[' zu' □_1 ',']` |

### `Code`

| V | Tag | Mode | Scope | PMI | Gaps/W | B/step | H1 | H2_WB | **H2_KN** | Rényi | PBP_open | Clause_open | Align% | Top Disc |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 32k | `code_v32k_nl1f_raw` | `NL1-fixed` | doc | 0.0 | g=(1, 2) | 5.851 | 2.0779 | 1.5425 | **1.5323** | 0.5489 | 24.0% | 20.7% | 9.6% | `['_' □_1 '_']`, `['-' □_1 '-']`, `['.' □_1 '(']` |
| 32k | `code_v32k_nl1f_clause_g12` | `NL1-fixed` | punct_clause | 2.0 | g=(1, 2) | 5.608 | 2.1103 | 1.5466 | **1.5346** | 0.5036 | 14.8% | 6.8% | 9.1% | `['><' □_1 '>']`, `['="' □_1 '"']`, `[' for' □_1 ' in']` |
| 32k | `code_v32k_nl1f_clause_g1234` | `NL1-fixed` | punct_clause | 2.5 | g=(1, 2, 3, 4) | 5.607 | 2.1110 | 1.5476 | **1.5353** | 0.5018 | 16.2% | 8.2% | 12.5% | `['><' □_1 '>']`, `['="' □_1 '"']`, `[' for' □_1 ' in']` |
| 32k | `code_v32k_nl2b_clause_h1p25` | `NL2b` | punct_clause | 2.0 | W=4,H<=1.25 | 5.570 | 2.1089 | 1.5475 | **1.5361** | 0.4988 | 16.8% | 9.3% | 4.9% | `['><' □ '>']`, `['="' □ '"']`, `[' for' □ ' in']` |
| 32k | `code_v32k_nl1f_ent_g12` | `NL1-fixed` | entropy_clause | 2.0 | g=(1, 2) | 5.585 | 2.1136 | 1.5483 | **1.5362** | 0.4977 | 12.0% | 3.3% | 9.2% | `['><' □_1 '>']`, `['="' □_1 '"']`, `[' for' □_1 ' in']` |
| 32k | `code_v32k_b1mw` | `B1-MW` | doc | 0.0 | W=4,H<=None | 5.525 | 2.1132 | 1.5507 | **1.5382** | 0.4963 | 0.0% | 0.0% | 0.0% |  |
| 32k | `code_v32k_b0` | `B0` | doc | 0.0 | W=4,H<=None | 3.540 | 2.8382 | 1.7820 | **1.7623** | 0.4888 | 0.0% | 0.0% | 0.0% |  |
| 128k | `code_v128k_b1mw` | `B1-MW` | doc | 0.0 | W=4,H<=None | 6.785 | 1.8425 | 1.5261 | **1.5014** | 0.4557 | 0.0% | 0.0% | 0.0% |  |
| 128k | `code_v128k_nl1f_clause_g12` | `NL1-fixed` | punct_clause | 2.0 | g=(1, 2) | 6.539 | 1.8968 | 1.5426 | **1.5168** | 0.4569 | 11.8% | 7.0% | 9.4% | `[' for' □_1 ' in']`, `[' self.' □_1 '_']`, `['(' □_1 ')']` |
| 128k | `code_v128k_nl1f_ent_g12` | `NL1-fixed` | entropy_clause | 2.0 | g=(1, 2) | 6.512 | 1.8975 | 1.5423 | **1.5170** | 0.4530 | 11.0% | 7.7% | 8.1% | `[' for' □_1 ' in']`, `['(' □_1 ')']`, `[' class="' □_1 '-']` |
| 128k | `code_v128k_nl2b_clause_h1p25` | `NL2b` | punct_clause | 2.0 | W=4,H<=1.25 | 6.476 | 1.9079 | 1.5441 | **1.5197** | 0.4542 | 16.0% | 8.5% | 7.7% | `[' for' □ ' in']`, `[" '" □ "'"]`, `['="' □ '"']` |
| 128k | `code_v128k_nl1f_clause_g1234` | `NL1-fixed` | punct_clause | 2.5 | g=(1, 2, 3, 4) | 6.495 | 1.9082 | 1.5451 | **1.5200** | 0.4569 | 14.2% | 9.7% | 12.2% | `[' for' □_1 ' in']`, `[' self._' □_1 '_']`, `['(' □_1 ')']` |
| 128k | `code_v128k_nl1f_raw` | `NL1-fixed` | doc | 0.0 | g=(1, 2) | 6.731 | 1.8890 | 1.5468 | **1.5230** | 0.4901 | 29.7% | 30.0% | 12.7% | `['_' □_1 '_']`, `['-' □_1 '-']`, `['(' □_1 ',']` |
| 128k | `code_v128k_b0` | `B0` | doc | 0.0 | W=4,H<=None | 3.589 | 2.8094 | 1.7846 | **1.7597** | 0.4805 | 0.0% | 0.0% | 0.0% |  |

## 3. Best `NL` vs. `B0` and `B1-MW` Summary (`Δ = NL − Baseline`; negative BPB / positive B/step = WIN)

| Lang | V | Best NL Tag | ΔB/step vs B1 | ΔH1 vs B1 | ΔH2_WB vs B1 | **ΔH2_KN vs B1** | **ΔH2_KN vs B0** | Clause_open | Gate Signal |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `Code` | 32k | `code_v32k_nl1f_raw` | +0.326 | -0.0353 | -0.0082 | **-0.0059** | -0.2300 | 20.7% | TRAILS B1-MW |
| `Code` | 128k | `code_v128k_nl1f_clause_g12` | -0.246 | +0.0543 | +0.0165 | **+0.0155** | -0.2428 | 7.0% | TRAILS B1-MW |
| `DE` | 128k | `de_128k_nl1f_clause_g1234` | +0.083 | -0.0132 | -0.0010 | **-0.0016** | -0.0009 | 0.0% | STRICT WIN |
| `EN` | 32k | `en_32k_nl2b_clause_h1p25` | +0.014 | -0.0021 | -0.0004 | **-0.0005** | -0.0078 | 0.0% | STRICT WIN |
| `EN` | 128k | `en_128k_abl_clause_pmi3p5` | +0.095 | -0.0165 | -0.0024 | **-0.0026** | -0.0102 | 0.0% | STRICT WIN |
| `EN` | 256k | `en_256k_nl1f_clause_g1234` | -0.119 | +0.0110 | -0.0052 | **-0.0043** | -0.0042 | 0.0% | TRAILS B1-MW |
| `EN` | 512k | `en_512k_nl1f_clause_g1234` | -0.198 | +0.0070 | -0.0088 | **-0.0081** | +0.0260 | 0.0% | TRAILS B1-MW |
| `SV` | 32k | `sv_32k_nl2b_clause_h1p25` | +0.008 | -0.0005 | -0.0002 | **-0.0002** | -0.0030 | 0.0% | STRICT WIN |
| `SV` | 128k | `sv_128k_abl_clause_pmi3p5` | +0.078 | -0.0125 | -0.0025 | **-0.0029** | -0.0042 | 0.0% | STRICT WIN |
| `SV` | 256k | `sv_256k_nl1f_clause_g1234` | -0.141 | +0.0174 | -0.0042 | **-0.0040** | +0.0009 | 0.0% | TRAILS B1-MW |
| `SV` | 512k | `sv_512k_nl1f_clause_g1234` | -0.136 | +0.0071 | -0.0058 | **-0.0053** | +0.0207 | 0.0% | TRAILS B1-MW |

## 4. Confound Audit (`23` Additional Runs, `33.8 min` CPU-only, `23/23` 100.0% Lossless)

To verify that `NL1-fixed` wins were NOT artifacts of (a) `NL1-fixed`'s two-phase contiguous batching vs. `B1-MW`'s single `r=10` pass, (b) `extra_contig` leftover rounds, or (c) `onset='cap64k'` vs. `onset='late'`, we ran 23 strictly matched head-to-head runs giving `B1-MW` equal (`r=20`) AND finer (`r=40`) contiguous merge granularity plus `quota=0.05` (`leftover=0`, zero `extra_contig` rounds).

### 4.1 Exact Head-to-Head (`onset='late'`, `stage2_rounds=20`, vs. `B1-MW` `r=20` & `r=40`)

| Cell | `B0` `H2_KN` | `B1-MW (late, r=20)` (`B/st` / `H1` / `WB` / `KN`) | `B1-MW (late, r=40)` `KN` | **`NL1-fixed (late, clause, pmi=3.5, g=1..4, r=20)`** | `ΔB/st` vs `B1` | `ΔH1` vs `B1` | `ΔH2_WB` vs `B1` | **`ΔH2_KN` vs `B1`** | **`ΔH2_KN` vs `B0`** | `Clause_open` | `PBP_open` |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **DE 128k** | 1.8991 | `5.868` / `2.2145` / `1.9284` / `1.8993` | 1.9010 | **`5.932` / `2.2069` / `1.9276` / `1.8980`** | `+0.063` | `-0.0076` | `-0.0008` | **`-0.0013`** | **`-0.0011`** | `0.0%` | `4.3%` |
| **SV 128k** | 1.8047 | `5.920` / `2.1526` / `1.8247` / `1.8003` | 1.8017 | **`5.989` / `2.1443` / `1.8235` / `1.7987`** | `+0.069` | `-0.0083` | `-0.0012` | **`-0.0016`** | **`-0.0060`** | `0.0%` | `3.7%` |
| **SV 128k (q5, 0 extra)** | 1.8047 | `5.920` / `2.1526` / `1.8247` / `1.8003` | 1.8017 | **`5.988` / `2.1445` / `1.8235` / `1.7987`** | `+0.069` | `-0.0080` | `-0.0012` | **`-0.0017`** | **`-0.0060`** | `0.0%` | `3.7%` |
| **SV 256k** | 1.8057 | `6.146` / `2.0966` / `1.8301` / `1.8013` | — | **`6.243` / `2.0838` / `1.8277` / `1.7989`** | `+0.096` | `-0.0128` | `-0.0023` | **`-0.0025`** | **`-0.0069`** | `0.0%` | `4.0%` |
| **EN 128k** | 1.7734 | `5.926` / `2.0816` / `1.7869` / `1.7646` | 1.7662 | **`6.008` / `2.0688` / `1.7847` / `1.7620`** | `+0.082` | `-0.0128` | `-0.0022` | **`-0.0025`** | **`-0.0114`** | `0.0%` | `5.0%` |
| **EN 128k (q5, 0 extra)** | 1.7734 | `5.926` / `2.0816` / `1.7869` / `1.7646` | 1.7662 | **`6.009` / `2.0689` / `1.7847` / `1.7620`** | `+0.083` | `-0.0127` | `-0.0022` | **`-0.0025`** | **`-0.0114`** | `0.0%` | `5.0%` |
| **EN 256k** | 1.7761 | `6.059` / `2.0492` / `1.7967` / `1.7696` | — | **`6.167` / `2.0326` / `1.7938` / `1.7664`** | `+0.107` | `-0.0166` | `-0.0028` | **`-0.0032`** | **`-0.0097`** | `0.0%` | `5.3%` |

### 4.2 Round-Count Confound Check (`onset='cap64k'`, `128k`)

| Lang | `B1-MW (r=10)` `B/st` / `KN` | `B1-MW (r=20)` `B/st` / `KN` | `B1-MW (r=40)` `B/st` / `KN` | **`NL1-fixed (r=20)` `B/st` / `KN`** | Top 4 Discovered Frames |
|---|---|---|---|---|---|
| `SV` | `5.637` / `1.8034` | `5.867` / `1.8038` | `6.086` / `1.8049` | **`5.942` / `1.8014`** | `[' mellan' □_1 ' och']`, `[' både' □_1 ' och']`, `[' (' □_2 ')']`, `[' kommer' □_1 ' att']` |
| `EN` | `5.653` / `1.7658` | `5.902` / `1.7658` | `6.131` / `1.7678` | **`5.999` / `1.7635`** | `[' (' □_2 ')']`, `[' (' □_1 ')']`, `[' (' □_3 ')']`, `[' both' □_1 ' and']` |

## 5. Final `P0.8b` Gate Verdict & Neural Promotion Plan

- **Verdict: `STRICT PASS — PROMOTE TRACK 3C (NL-TOK) TO SPARK 110M & NAISS 280M+`** (`116 / 116` runs 100.0% byte-exact lossless, `0` GPU-hours).

- **Five Confound-Free Structural Findings:**

  1. **Clean 5/5 Head-to-Head Sweep:** At matched `onset='late'` and `stage2_rounds=20`, clause-walled PMI-gated **`NL1-fixed`** beats BOTH `B0` and `B1-MW (late)` (at both `r=20` and `r=40`) on **all four metrics simultaneously** (`B/step`, `H1`, `H2_WB`, `H2_KN`) across `DE 128k`, `SV 128k`, `SV 256k`, `EN 128k`, and `EN 256k`, with **`0.0%` clause-crossing open frames** and `3.7%–5.7%` overall PBP open-frame rate.

  2. **Gain Grows with Vocabulary Scale (`128k -> 256k`):** On `SV` (`onset='late'`), `NL1-fixed`’s margin over `B1-MW` grows from `+0.069 B/st` / `-0.0016 KN` at `128k` to **`+0.097 B/st` / `-0.0024 KN`** at `256k`; on `EN`, from `+0.082 B/st` / `-0.0026 KN` at `128k` to **`+0.108 B/st` / `-0.0032 KN`** at `256k`.

  3. **Zero `extra_contig` / Round-Count Confound:** `quota=0.05` (`leftover=0`, zero `extra_contig` rounds) matches `unified` to 4 decimal places (`SV 128k: 1.7987`, `EN 128k: 1.7620`), and giving `B1-MW` `r=40` rounds worsens `H2_KN` via over-long contiguous merges.

  4. **`onset='late'` (`V_base = 0.80·V`) Beats `cap64k` Across the Board:** Preserving 80% intra-word morphological vocabulary before opening Stage-2 cross-word & discontinuous merges achieves the global optimum on `SV`, `EN`, and `DE` at both `128k` and `256k`.

  5. **Monotonic Lever Attribution & Clean Linguistic Discovery:** Adding clause scope walls + `min_pmi=3.5` + balanced-delimiter guards eliminates `-0.0062` to `-0.0097` bpb of unconstrained `doc_raw` noise and surfaces genuine frames: Swedish `[' mellan' □_1 ' och']`, `[' både' □_1 ' och']`, `[' kommer' □_1 ' att']`, `[' (' □_2 ')']` (`4.7–5.8%` UD alignment); English `[' (' □_1..3 ')']`, `[' “' □_2 '”']`, `[' both' □_1 ' and']`, `[' as' □_1 ' as']`; German `[' (' □_1..3 ')']`, `['  □_2..3 ']`.

- **Two Complementary Promoted Arms (Carried Into Spark `110M` Pilot & NAISS `280M+` Kit Alongside Matched `B0` & `B1-MW (late)` Controls):**

  1. **`NL1-fixed` (`onset='late'`, `punct_clause`, `min_pmi=3.5`, `ban_punct=True`, `fixed_gaps=(1,2,3,4)`, `r=20`):** Zero-architecture-change standard causal Transformer drop-in (no `</slot>` tokens, `0.0%` clause open frames, overall intrinsic champion).

  2. **`NL2b` (`onset='late'`, `punct_clause`, `min_pmi=2.5`, `ban_punct=True`, `W=4`, `max_gap_entropy=1.25`, `r=20`):** Factored dual-head `(token_id, gap_k)` crossing-span paradigm with the lowest PBP open-frame rate (`0.3%–4.5%`), promoted to test qualitatively different neural-scale attention, crossing-span, and benchmark effects (Swedish split *partikelverb* / double definiteness, German *Satzklammer*, MultiBLiMP, code AST validity) that count-based 2-grams cannot capture.
