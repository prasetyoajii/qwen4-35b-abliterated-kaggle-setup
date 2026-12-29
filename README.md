<div align="center">

# Qwen4-35B-A3B Abliterated di Kaggle 2×T4

### llama.cpp · UD-Q4_K_M · MTP · Vision · OpenAI-Compatible API

[![Kaggle](https://img.shields.io/badge/Kaggle-T4%20x2-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/docs/notebooks)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-CUDA%2012.8-111827?style=for-the-badge)](https://github.com/ggml-org/llama.cpp)
[![Qwen4](https://img.shields.io/badge/Qwen4-35B--A3B%20Abliterated-7C3AED?style=for-the-badge)](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI--Compatible-10B981?style=for-the-badge)](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

Notebook siap pakai untuk menjalankan **Qwen4-35B-A3B abliterated (UD-Q4_K_M + MTP)** di Kaggle **GPU T4 ×2**, lengkap dengan download model, server `llama.cpp`, smoke test, Cloudflare Quick Tunnel, dan konfigurasi klien OpenAI-compatible.

</div>

---

## ⚠️ Syarat penggunaan

- **Akun Kaggle wajib sudah verifikasi nomor telepon.** Kaggle membatasi akses **GPU** (termasuk GPU T4 ×2) dan **Internet** hanya untuk akun yang nomor teleponnya sudah terverifikasi. Tanpa verifikasi, opsi accelerator GPU dan Internet tidak bisa dipakai sehingga notebook ini tidak dapat dijalankan.
- Lakukan verifikasi di Kaggle: **Settings → Phone verification** (atau ikuti tautan verifikasi yang muncul saat mencoba mengaktifkan GPU).
- Notebook ini hanya untuk eksperimen lokal/pribadi. Gunakan secara bertanggung jawab dan patuhi hukum serta kebijakan Kaggle, Hugging Face, dan Cloudflare.
- Jangan membagikan URL tunnel Cloudflare maupun API key `sk-qwen4-...` milikmu.

---

## ✨ Tentang repo ini

Repo ini berisi satu notebook utama:

```text
qwen4-35b-abliterated-kaggle.ipynb
```

Notebook ini adalah **turunan dan pengembangan dari referensi setup berbasis Ollama**. Alur dasarnya tetap sama — cek resource, verifikasi model, jalankan server lokal, smoke test, buka tunnel publik, dan ekspor config klien — tetapi runtime-nya diganti ke **llama.cpp**.

Tidak ada bobot model yang disimpan di repo ini. Notebook mengunduh file dari Hugging Face dengan revisi pinned atau memakai dataset Kaggle yang di-attach.

---

## 🧭 Kenapa llama.cpp, bukan Ollama?

Qwen4 `UD-Q4_K_M` berukuran total **33,6 GiB** karena terdiri dari dua bagian: shard transformer + MTP (~22 GiB) dan tabel PLE/ngram (~10,7 GiB). Di 2×T4 (total VRAM ~30 GiB), shard utama harus berada di GPU sedangkan tabel PLE harus tetap di RAM.

| Aspek | Ollama | llama.cpp (notebook ini) |
|---|---|---|
| Penempatan tabel PLE | Otomatis, sulit dikontrol eksplisit | `-ot per_layer_token_embd=CPU` |
| Pembagian 2 GPU | Terbatas / auto | `--split-mode tensor` (fallback `layer`) |
| MTP draft depth | Default model | `--spec-type draft-mtp --spec-draft-n-max 2` |
| KV cache 128K | Global env | `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` |
| Penyimpanan GGUF | `ollama create` menyalin ke blob store (`OLLAMA_MODELS`) | Dibaca langsung dari `/kaggle/input` atau `/tmp` (mmap) |
| Ruang disk untuk model 33,6 GiB | Berpotensi dobel saat import lokal | Tanpa copy kedua |
| Vision + MTP | Tergantung build | `--no-mmproj-offload` untuk menjaga VRAM |

Karena itu notebook ini memakai `llama-server` dan menyediakan fallback konfigurasi otomatis jika startup gagal.

---

## 📦 Model yang dipakai

| Komponen | Detail |
|---|---|
| Repositori | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) |
| Revisi pinned | `f0341d188c5a9b7b1189705216afc071a94646c7` |
| Shard 1 (transformer + MTP) | `UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf` — **22,04 GiB** |
| Shard 2 (PLE/ngram, wajib) | `UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf` — **10,73 GiB** |
| Projector vision | `mmproj-BF16.gguf` — **0,84 GiB** |
| Total unduhan | **33,61 GiB / 36,09 GB** |
| Arsitektur | Qwen4 hybrid MoE (~35B main + ~20,5B PLE, ~3,8B aktif/token), konteks native 1M, vision, tools, thinking, MTP bawaan |
| Klaim uncensored | Rilis abliterated SC117: 10/100 refusal (thinking off), 5/100 (thinking high), macro KLD 0,03695, ΔPPL -0,478% |
| Lisensi model | Apache-2.0 |

> Shard 1 sudah berisi kepala MTP. Shard 2 adalah tabel PLE dan **wajib ada** — bukan model kedua. Jangan mencampur shard dari tier kuantisasi berbeda. Notebook memakai konteks **128K** (131.072 token), bukan 1M penuh, agar muat di VRAM 2×T4.

---

## 🚀 Fitur notebook

- ✅ **Pinned & reproducible** — revisi Hugging Face dan ukuran byte diverifikasi sebelum download.
- ✅ **Auto-detect Kaggle Dataset** — jika 3 file ada di `/kaggle/input`, download 33,6 GiB dilewati.
- ✅ **Fallback download** — tanpa dataset, file diunduh ke `/tmp` memakai `huggingface_hub` + `hf_xet`.
- ✅ **Install otomatis** — llama.cpp prebuilt CUDA 12.8 (memilih release yang lengkap `llama-*` + `cudart-*`).
- ✅ **Optimasi 2×T4** — tensor split, PLE di CPU, KV cache `q8_0`, flash attention, MTP draft 2, projector vision di CPU.
- ✅ **Fallback startup** — tensor 128K → layer 128K → tensor 64K → layer 32K tanpa MTP.
- ✅ **Smoke test lengkap** — chat OpenAI-compatible, tool calling, input gambar, pengukuran tok/s + acceptance MTP.
- ✅ **Upload dataset opsional** — cell upload siap pakai (default `RUN_UPLOAD = False`) untuk menyimpan model dari `/tmp` ke private Kaggle Dataset.
- ✅ **Cloudflare Quick Tunnel** — retry otomatis saat kena rate limit, verifikasi API publik, ekspor `qwen4-api.json` & `qwen4-api.env`.
- ✅ **Autentikasi nyata** — `llama-server` dijalankan dengan `--api-key`; request tanpa Bearer key ditolak.
- ✅ **Keep-alive cell** — mencegah Kaggle mematikan interactive session setelah ~20 menit idle saat kamu mengobrol lewat API/tunnel.

---

## 📁 Struktur repo

```text
.
├── qwen4-35b-abliterated-kaggle.ipynb   # Notebook utama (27 cell)
├── README.md                            # Dokumentasi ini
├── .env.example                         # Template kredensial (aman di-commit)
├── .gitignore                           # Mengabaikan .env, checkpoint, log, dan file secret
└── .env                                 # Lokal saja — TIDAK di-commit
```

---

## ⚡ Flow

```mermaid
flowchart TD
    A["1. Cek 2×T4, RAM, scratch /tmp"] --> B["2. Verifikasi file HF pinned"]
    B --> C["3. Install llama.cpp CUDA 12.8 + Cloudflared"]
    C --> D{"3 file ada di /kaggle/input?"}
    D -- Ya --> E["Pakai langsung via mmap read-only"]
    D -- Tidak --> F["Download 33,6 GiB ke /tmp"]
    F --> G["Catatan dataset: upload /tmp ke private Kaggle Dataset"]
    G -. Attach di sesi berikutnya .-> D
    E --> H["5. Start llama-server<br/>128K · q8_0 KV · PLE CPU · tensor split · MTP 2"]
    F --> H
    H --> I["6. Smoke test: chat · tools · vision · ukur tok/s"]
    I --> J["7-8. Cloudflare Quick Tunnel + ekspor config"]
    J --> K["9. Verifikasi API publik /v1"]
```

Urutan detail di notebook:

1. **Cek GPU, RAM, dan scratch** — memastikan dua T4 terdeteksi dan ruang `/tmp` cukup.
2. **Verifikasi repo Hugging Face** — cek 3 file pinned beserta ukuran byte.
3. **Install llama.cpp & helper** — prebuilt CUDA 12.8 + `huggingface_hub` + `hf_xet`.
4. **Sumber model** — deteksi `/kaggle/input`, atau download ke `/tmp` (butuh ≥42 GiB bebas). Tersedia **cell upload opsional** (`RUN_UPLOAD = True`) untuk membuat private Kaggle Dataset dari `/tmp`.
5. **Jalankan `llama-server`** — konteks 128K, KV `q8_0`, PLE di CPU, tensor split, MTP draft 2, fallback otomatis.
6. **Smoke test lokal** — chat `/v1`, tool calling, vision, ukur `tok/s` dan acceptance MTP.
7. **Install Cloudflare Tunnel**.
8. **Start tunnel & ekspor config** — simpan `qwen4-api.json` dan `qwen4-api.env` di `/kaggle/working`.
9. **Verifikasi API publik** — `/v1/models` dan chat lewat Cloudflare.
10. **Hubungkan klien/agen** — contoh OpenAI Python, environment variable, dan cURL.

---

## 📋 Persyaratan Kaggle

| Kebutuhan | Nilai |
|---|---|
| Accelerator | **GPU T4 ×2** |
| Internet | **On** |
| RAM | ~29 GiB (tabel PLE memakai ~10,7 GiB) |
| Scratch `/tmp` | ≥ **42 GiB bebas** jika download di sesi ini; dataset attached hanya butuh ruang kecil |
| Batas Output `/kaggle/working` | ~19,5 GB — hanya untuk log & config kecil; model tidak disimpan di sini |
| Akun | **Wajib verifikasi nomor telepon** agar GPU T4 ×2 dan Internet bisa diaktifkan di Kaggle |

---

## 🏁 Quick Start

1. **Download notebook** `qwen4-35b-abliterated-kaggle.ipynb` atau buka langsung di Kaggle (**Create → New Notebook → File → Import Notebook**).
2. Buka **Settings / Session options**:
   - **Accelerator:** GPU T4 ×2
   - **Internet:** On
3. Jalankan notebook dari atas ke bawah (**Run All**), atau cell per cell.
4. Tanpa dataset attached, notebook akan mengunduh 3 file model ke `/tmp/qwen4-abliterated` (33,6 GiB). Pastikan cell 1 menunjukkan scratch `/tmp` ≥ 42 GiB.
5. Setelah server siap, notebook mencetak:
   - **Base URL:** `https://<acak>.trycloudflare.com/v1`
   - **API key:** `sk-qwen4-...` (di-generate dan di-enforce)
   - **Model:** `qwen4-35b-abliterated`
   - **Timing:** `predicted_per_second`, `prompt_per_second`, acceptance MTP
6. Masukkan Base URL + API key + model ke klien OpenAI-compatible atau agen favoritmu (contoh di bawah).

> URL tunnel dan API key hanya hidup selama sesi Kaggle aktif. Session baru = URL baru (dan key baru jika tidak memakai Kaggle Secret).

### 🕒 Mencegah session mati saat mengobrol dengan model

Kaggle mematikan **interactive session** setelah ±20 menit tanpa aktivitas di UI notebook, walaupun kamu masih mengirim chat lewat OpenCode/API. Request ke `llama-server` via tunnel tidak dihitung sebagai aktivitas notebook.

Notebook menyediakan **cell Keep-alive (Bagian 11)**:

- **Interactive:** biarkan cell keep-alive tetap running selama memakai API. Tekan Stop/Interrupt kalau perlu mengedit notebook — server & tunnel tetap hidup.
- **Paling andal — background:** attach dataset model, lalu **Save Version → Save & Run All (Commit)**. Cell keep-alive menahan run sampai `MAX_KEEPALIVE_HOURS` (default 6 jam) dan browser boleh ditutup. URL + API key ada di log run / `qwen4-api.env`.
- Cell memantau `llama-server` dan `cloudflared` setiap 60 detik; kalau salah satu mati, hentikan cell lalu jalankan ulang cell terkait.
- Batas keras Kaggle tetap berlaku (maks 12 jam GPU, kuota mingguan). Hentikan sesi setelah selesai.

---

## 💾 Menyimpan model ke Kaggle Dataset (opsional)

Tujuan: sesi berikutnya **tidak perlu download 33,6 GiB lagi**.

> Notebook **tidak bisa menulis langsung ke `/kaggle/input`** karena mount tersebut read-only. Upload `/tmp` via Kaggle API/CLI akan membuat **private Kaggle Dataset** di cloud Kaggle; dataset itu baru muncul di `/kaggle/input/...` setelah di-attach pada sesi berikutnya.

> ⚠️ **Jangan memakai menu “Remote Files” Kaggle untuk link Hugging Face 23 GB+ ini.** Importer Remote Files sering gagal dengan pesan *failed to access file* untuk file besar/redirect, walaupun link Hugging Face-nya valid. Gunakan download di dalam notebook lalu upload dari `/tmp`.

### Langkah-langkah

1. Jalankan notebook **tanpa dataset attached** sampai cell download (Bagian 4) selesai. File akan berada di:

   ```text
   /tmp/qwen4-abliterated/
   ├── UD-Q4_K_M/
   │   ├── Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf
   │   └── Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf
   └── mmproj-BF16.gguf
   ```

2. Siapkan kredensial Kaggle:
   - **Di Kaggle Notebook:** tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di **Add-ons → Secrets**, lalu aktifkan untuk notebook ini.
   - **Di lokal / repo:** salin `.env.example` menjadi `.env`, lalu isi kredensial asli. `.env` sudah di-`.gitignore` dan **tidak akan ikut ter-push**.

   ```bash
   cp .env.example .env
   # edit .env -> isi KAGGLE_USERNAME dan KAGGLE_KEY
   ```

3. Jalankan cell **upload opsional** yang ada tepat setelah cell download (cell setelah catatan dataset):
   - Default-nya `RUN_UPLOAD = False` agar `Run All` tidak otomatis meng-upload 33,6 GiB setiap sesi.
   - Ubah menjadi `RUN_UPLOAD = True`, lalu jalankan cell tersebut.
   - Cell akan membuat `dataset-metadata.json`, membuat dataset baru dengan `kaggle datasets create -p /tmp/qwen4-abliterated --dir-mode tar`, atau otomatis `kaggle datasets version` jika dataset sudah ada.

   Jika ingin menjalankan manual lewat console/terminal Kaggle, perintah intinya:

   ```bash
   pip install -q kaggle
   kaggle datasets create -p /tmp/qwen4-abliterated --dir-mode tar
   # Jika dataset sudah ada:
   # kaggle datasets version -p /tmp/qwen4-abliterated -m "Qwen4 UD-Q4_K_M + mmproj" --dir-mode tar
   ```

4. Sesi berikutnya: buka notebook → **Add Input** → pilih private dataset tersebut. Kaggle me-mount-nya read-only di `/kaggle/input/<nama-dataset>/...`. Notebook mendeteksi 3 file berdasarkan nama + ukuran byte, melewati download, dan `llama.cpp` membaca langsung dari `/kaggle/input` tanpa copy ke `/tmp`.

Dataset berukuran 33,6 GiB, jauh di bawah limit **200 GB per dataset** Kaggle. Upload 33,6 GiB membutuhkan waktu dan memakai durasi sesi, jadi lakukan sekali saja.

---

## ⚙️ Konfigurasi penting

| Flag / setting | Nilai | Alasan |
|---|---|---|
| `--model` | shard 1 `...00001-of-00002.gguf` | Shard 2 ditemukan otomatis di folder yang sama |
| `--mmproj` | `mmproj-BF16.gguf` | Mengaktifkan input gambar/video |
| `--no-mmproj-offload` | aktif | Encoder vision di CPU, hemat VRAM |
| `--ctx-size` | `131072` | Konteks 128K; turunkan jika OOM |
| `--split-mode` | `tensor` (fallback `layer`) | Kedua T4 bekerja untuk setiap token |
| `-ot per_layer_token_embd=CPU` | aktif | Tabel PLE ~10,7 GiB di RAM, bukan VRAM |
| `--flash-attn` | `on` | Efisiensi perhatian di GPU |
| `--cache-type-k/v` | `q8_0` | KV cache 8-bit, hemat VRAM |
| `--spec-type draft-mtp --spec-draft-n-max 2` | `2` | MTP bawaan Qwen4 dengan 2 token draft |
| `--cache-ram` | `0` | Tidak menambah cache prompt di RAM |
| `--batch-size` / `--ubatch-size` | `2048` / `1024` | Throughput prompt processing |
| `--parallel` | `1` | Satu slot, konteks 128K penuh untuk satu request |
| `--jinja` | aktif | Chat template Qwen4 (tools, thinking) |
| `--no-webui` | aktif | Kurangi permukaan akses publik |
| `--api-key` | generated `sk-qwen4-...` | Bearer auth di-enforce oleh llama-server |

`NUM_CTX`, `DRAFT_NUM_PREDICT`, dan konstanta lain berada di cell konfigurasi pertama notebook.

---

## 📊 Estimasi performa di 2×T4

| Kondisi | Perkiraan generasi | Catatan |
|---|---:|---|
| Prompt pendek/menengah, tensor split + MTP 2 | **35–55 tok/s** | Kode/structured output kadang ~60 tok/s |
| Konteks 64K–128K | **25–40 tok/s** | Tergantung acceptance draft MTP |
| Prompt processing (prefill) | ~600–1.100 tok/s | Prompt 128K penuh bisa 2–4 menit |

**Contoh hasil pengukuran sesi validasi:** ±**64,7 tok/s** decode untuk prompt pendek dengan MTP **99/110** draft diterima, dan smoke test vision berhasil setelah projector dipindah ke CPU.

> Kecepatan tidak dijamin selalu di atas 35 tok/s di semua panjang konteks. Notebook mencetak timing asli setelah server siap. Jika di bawah target:
> - matikan thinking dengan `"reasoning_effort": "none"`,
> - coba `DRAFT_NUM_PREDICT = 1` atau `0`,
> - pastikan split `tensor` dan hanya PLE yang di CPU,
> - turunkan konteks ke 64K jika VRAM mepet.

---

## 🔌 Menghubungkan klien

Ganti `YOUR_TUNNEL`, `YOUR_GENERATED_API_KEY`, dan `qwen4-35b-abliterated` sesuai output notebook.

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://YOUR_TUNNEL.trycloudflare.com/v1",
    api_key="YOUR_GENERATED_API_KEY",
)

response = client.chat.completions.create(
    model="qwen4-35b-abliterated",
    messages=[{"role": "user", "content": "Hello"}],
    extra_body={"reasoning_effort": "none"},  # matikan thinking untuk balasan cepat
)
print(response.choices[0].message.content)
```

### Environment variable

```bash
export OPENAI_BASE_URL="https://YOUR_TUNNEL.trycloudflare.com/v1"
export OPENAI_API_KEY="YOUR_GENERATED_API_KEY"
export OPENAI_MODEL="qwen4-35b-abliterated"
```

### cURL

```bash
curl "$OPENAI_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-abliterated",
    "messages": [{"role": "user", "content": "Hello"}],
    "reasoning_effort": "none"
  }'
```

### Contoh config OpenCode / klien OpenAI-compatible

```jsonc
{
  "providers": {
    "kaggle": {
      "name": "Kaggle Local AI",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "https://YOUR_TUNNEL.trycloudflare.com/v1",
        "apiKey": "YOUR_GENERATED_API_KEY"
      },
      "models": {
        "qwen4-35b-abliterated": {
          "name": "My AI (Qwen4 35B-A3B Abliterated, 128k, MTP)",
          "modelID": "qwen4-35b-abliterated",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
            "output": ["text"],
            "reasoning": { "supported": true, "toggle": true }
          },
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

**Kontrol thinking:**

- `"reasoning_effort": "none"` → thinking off, balasan cepat.
- `"reasoning_effort": "low"` / `"high"` / `"xhigh"` → thinking aktif dengan level berbeda.
- Tanpa field tersebut, model memakai mode thinking default.

---

## 🛠️ Troubleshooting singkat

| Masalah | Penanganan |
|---|---|
| CUDA OOM saat startup | Notebook fallback otomatis ke layer split → 64K → 32K tanpa MTP. Bisa juga turunkan `--ubatch-size` ke `512`, `NUM_CTX = 65536`, atau pakai `UD-IQ4_XS` |
| Tensor split gagal/abort | Otomatis retry dengan `--split-mode layer`; lebih lambat sedikit tapi biasanya stabil |
| Vision bikin server mati | Notebook memakai `--no-mmproj-offload` dan auto-restart server teks. Jika masih gagal, turunkan konteks ke 64K atau set `DRAFT_NUM_PREDICT = 0` |
| Kecepatan < 35 tok/s | Kirim `"reasoning_effort": "none"`, cek acceptance MTP, coba `DRAFT_NUM_PREDICT = 1`, pastikan split `tensor` |
| Scratch `/tmp` kurang | Butuh ≥ 42 GiB untuk download penuh; attach dataset untuk skip download |
| Dataset tidak terdeteksi | Pastikan 3 file ada di `/kaggle/input` dengan nama + ukuran byte persis; shard 1 & 2 satu folder |
| Remote Files Kaggle gagal | Jangan pakai Remote Files untuk link HF 23 GB+; download di notebook lalu upload dari `/tmp` via Kaggle API/CLI |
| Tunnel gagal / rate limit | Cell tunnel retry otomatis hingga 6 kali; jalankan ulang cell tunnel jika perlu |
| Auth error | Gunakan API key `sk-qwen4-...` yang dicetak notebook dan base URL berakhiran `/v1` |
| Sesi Kaggle mati saat ngobrol | Biarkan cell **Keep-alive (Bagian 11)** tetap running, atau jalankan lewat **Save & Run All (Commit)** agar tidak terkena idle timeout 20 menit |
| Download terputus | Jalankan ulang cell model; `huggingface_hub` melanjutkan file yang sudah selesai |

Log utama:

- Server: `/kaggle/working/llama-server.log`
- Tunnel: `/kaggle/working/cloudflared.log`
- Config: `/kaggle/working/qwen4-api.json` dan `/kaggle/working/qwen4-api.env`

---

## 🔐 Catatan keamanan

- `llama-server` dijalankan dengan `--api-key`; **jangan bagikan** URL tunnel + API key.
- API key di-generate ulang per sesi kecuali kamu mengisi secret `LLAMA_API_KEY` di Kaggle Secrets.
- Jangan commit file `.env`, `qwen4-api.env`, `qwen4-api.json`, log, atau kredensial Kaggle ke Git — semuanya sudah dicantumkan di `.gitignore`. Hanya `.env.example` yang berisi placeholder dan aman di-commit.
- Di mesin lokal: `cp .env.example .env` lalu isi kredensial; file `.env` akan diabaikan Git. Cek dengan `git status --ignored` bila ragu.
- Tunnel Cloudflare bersifat sementara dan mati saat sesi Kaggle berakhir.
- Notebook mematikan Web UI llama.cpp (`--no-webui`) dan hanya listen di `127.0.0.1`.

---

## 🙏 Kredit & referensi

- **Model:** [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) — dirilis berdasarkan [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) dan kuantisasi [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- **Runtime:** [llama.cpp](https://github.com/ggml-org/llama.cpp) — server OpenAI-compatible, dukungan Qwen4, MTP, dan multimodal.
- **Referensi awal:** `all_uncensored_ai_kaggle_ollama.ipynb` (setup berbasis Ollama) yang menjadi dasar alur notebook ini.
- **Tunnel:** Cloudflare Quick Tunnel via `cloudflared`.

---

<div align="center">

**Dibuat untuk eksperimen lokal di Kaggle 2×T4.**  
Jangan gunakan untuk hal yang melanggar hukum atau kebijakan platform. Gunakan dengan tanggung jawabmu sendiri.

</div>
