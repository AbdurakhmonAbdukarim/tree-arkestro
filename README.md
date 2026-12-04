# tree-orchestrator

Kichik lokal model (`qwen2.5-coder:3b` / `7b`, 4 GB VRAM, Ollama) foydalanuvchi so'ragan
**istalgan ishni** — kod, hujjat, tahlil, buyruqlar — daraxtga bo'lib, **qadamma-qadam**
bajarishi uchun orkestrator. Katta model hammasini bitta uzun kontekstda ushlay oladi;
kichik model esa adashadi. Shuning uchun har qadam **yangi, toza sessiyada** (4–8K)
bajariladi va unga faqat kerakli xotira bo'lagi beriladi.

## Qanday ishlaydi

```
so'rov
  │
  ▼  PASTGA: dinamik bo'linish (har tugun = 1 yangi sessiya)
root ─┬─ A ─┬─ A1  <write_file src/x.py>
      │     └─ A2  <run_command>
      ├─ B         <answer>
      └─ C ─┬─ C1 ─┬─ ...      (katta qism chuqurroq, kichigi sayozroq)
  │
  ▼  IJRO: chapdan o'ngga, chuqurlikka qarab, bitta-bittadan
  │        har qadam natijasi: qisqa xulosa + aniq faktlar (nomlar, yo'llar, tiplar)
  │
  ▼  YUQORIGA: guruh tugagach — "done_when" bajarildimi? xulosaga siqish,
               yetishmagan ish bo'lsa yangi qadam qo'shish
```

**Tugun** = `goal` (nima qilish), `done_when` (qachon tugagan hisoblanadi), holat, natija.

**Bitta qadam (leaf)** — quyidagilardan biri:
| amal | nima qiladi |
|---|---|
| `write_file` | bitta faylni to'liq yozadi (har qanday til). `.py`/`.json` tekshiriladi, xato bo'lsa xato matni bilan qayta yoziladi |
| `run_command` | bitta buyruq. **Har doim sizdan tasdiq so'raladi**: `[y]es / [n]o, skip / [e]dit / [q]uit`. Xavfli buyruqlarda ogohlantirish |
| `answer` | matn: tushuntirish, tahlil, reja, hujjat bo'limi → `workflow/answers/` |
| `profile` | butun tugunni tayyor ixtisoslashgan pipeline'ga beradi (hozir `fastapi_crud`) |

**Dinamik bo'linish.** Har tugun uchun model hal qiladi: bitta qadammi yoki 2–6 bolaga
bo'lishmi. Kafolatlar: javob tekshiriladi va kerak bo'lsa qayta so'raladi; bitta bolaga
"bo'lish" qabul qilinmaydi; `--max-depth` ga yetgan tugun majburan bitta qadam bo'ladi;
model baribir javob berolmasa, tugun `answer` qadamiga aylanadi. Reja har doim tugaydi.

**Xotira (Long/Integer muammosining umumiy yechimi).** Har qadam o'zidan keyin xulosa va
aniq faktlar qoldiradi (`.py` fayllarda nomlar va imzolar koddan `ast` bilan o'qiladi —
model aytganiga emas, haqiqatga tayaniladi). Yangi sessiya ko'radi: asosiy maqsad, daraxtdagi
joyi, **o'zidan oldingi** qadamlar natijasi (avval eng yaqinlari, token byudjetigacha) va
workspace'dagi fayllar ro'yxati. Guruh tugagach, uning ichki tafsilotlari bitta xulosaga
siqiladi, lekin aniq faktlar saqlanib qoladi.

**Xato bo'lsa.** Buyruq yiqilsa (exit ≠ 0) u ikki qadamga aylanadi: `fix` (xato matni bilan,
odatiy vazifa kabi rejalashtiriladi) va `retry` (o'sha buyruq, yana tasdiq bilan). Ko'pi bilan
2 marta. Boshqa tuzatib bo'lmas xatoda jarayon to'xtaydi: keyingi qadamlar unga tayanishi mumkin.

**To'xtash va davom ettirish.** Holat har o'zgarishdan keyin `tree.json` ga yoziladi.
`q` bosilsa, Ctrl+C yoki quvvat o'chsa — `build` aynan shu qadamdan davom etadi, bajarilganlar
qayta qilinmaydi.

## O'rnatish (4 GB kartali noutbukda)

Python 3.10+ va Ollama kerak (https://ollama.com/download).
```powershell
ollama pull qwen2.5-coder:3b
```
```powershell
git clone <repo-url> tree-orchestrator; cd tree-orchestrator; python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
```powershell
.\.venv\Scripts\python.exe -m orchestrator doctor
```
Orkestrator faqat standart kutubxona bilan ishlaydi. `requirements.txt` — testlar va
`fastapi_crud` profili yaratgan loyihani tekshirish uchun.

## Ishlatish

Reja → ko'rib chiqish → ijro:
```powershell
.\.venv\Scripts\python.exe -m orchestrator run "Python'da CSV fayldan o'rtacha baho hisoblaydigan CLI yoz, README qo'sh va sinab ko'r" -o runs/grades
```
`run` avval daraxtni ko'rsatadi va `Start executing this plan? [y/N]` deb so'raydi.
Alohida ham mumkin:
```powershell
.\.venv\Scripts\python.exe -m orchestrator plan "<so'rov>" -o runs/x --goals
```
`runs/x/workflow/tree.json` ni xohlasangiz qo'lda tahrirlang, keyin:
```powershell
.\.venv\Scripts\python.exe -m orchestrator build -o runs/x
```
Holat: `status -o runs/x --goals`. Opsiyalar: `--model qwen2.5-coder:7b`, `--num-ctx 4096`,
`--max-output 2048`, `--max-depth 5`.

FastAPI profilini to'g'ridan ishlatish: `python -m orchestrator crud run "<entity tavsifi>" -o runs/api`.

## Natija

```
runs/x/
  workspace/              qadamlar yozgan fayllar; buyruqlar shu yerda ishlaydi
  workflow/tree.json      daraxt, har tugun holati, xulosa va faktlari
  workflow/report.md      yakuniy hisobot: natija, daraxt, har qadam, barcha answer'lar
  workflow/answers/       answer qadamlari matni
  workflow/logs/          HAR BIR model chaqiruvi: prompt, javob, token, vaqt
  workflow/profiles/      profillarning ichki holati
```
Model qayerda adashganini `logs/` dan ko'rasiz.

## Kod tuzilishi

```
orchestrator/
  llm.py                 Ollama (har chaqiruv toza sessiya), log, JSON ajratish
  cli.py                 plan / build / run / status / doctor / crud
  core/
    task_tree.py         daraxt, holatlar, qadamma-qadam navbat
    memory.py            sessiyaga beriladigan xotira bo'lagi
    decompose.py         "bitta qadammi yoki bo'lishmi" + tekshiruv
    actions.py           write_file / run_command (tasdiq) / answer / profile
    engine.py            ijro sikli, yuqoriga yig'ish, fix+retry, hisobot
    prompts.py           promptlar
  profiles/
    fastapi_crud/        qat'iy FastAPI CRUD pipeline (kontraktlar, smoke test, fix-loop)
```
Yangi profil qo'shish: `profiles/<nom>/` da `DESCRIPTION` va `run(...)` yozib,
`profiles/__init__.py` dagi `PROFILES` ga qo'shish. Planner uni avtomatik taklif qiladi.

## Testlar

GPU'siz, "soxta Qwen" bilan, kichik modelga xos xatolar bilan:
```powershell
.\.venv\Scripts\python.exe -m pytest
```
Sinalganlar: ichma-ich bo'linish; sintaksis xatosi → qayta yozish; oldingi qadamdagi aniq
nom keyingi promptga tushishi; noto'g'ri import → buyruq yiqiladi → fix + retry; ota tugun
yetishmagan ishni topib yangi qadam qo'shishi; foydalanuvchi buyruqni o'tkazib yuborishi va
to'xtatib keyin davom ettirishi; chuqurlik chegarasi; tugunni `fastapi_crud` profiliga berish.

## Cheklovlar va keyingi qadamlar
* **Haqiqiy Qwen bilan hali sinalmagan.** Birinchi ish: 4 GB kartada bir nechta turli
  so'rovni yurgizib, `logs/` bo'yicha promptlarni sozlash.
* Eng og'ir qaror — "bu bitta qadammi?". 3B model bunda adashishi mumkin; 7B yaxshiroq.
  Keyin faqat rejalashtirishni kuchliroq modelga berish opsiyasi qo'shilishi mumkin.
* Juda katta faylni bir necha qadamga bo'lib yozish yo'q (eng kichik birlik — bitta fayl).
* `write_file` faqat `.py` va `.json` ni tekshiradi; boshqa tillar uchun tekshiruv
  `run_command` qadamlari (build, test) orqali bo'ladi.
* Qadamlar ketma-ket bajariladi, parallel emas.
* Hermes Agent ulanmagan: u kamida 64K kontekst talab qiladi.
