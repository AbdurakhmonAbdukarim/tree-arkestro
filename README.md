# tree-orchestrator

Kichik lokal model (`qwen2.5-coder:3b` / `7b`, 4 GB VRAM, Ollama) bilan ko'p faylli loyiha
qurish uchun orkestrator. Katta model butun loyihani bitta kontekstda yoza oladi, kichik
model esa adashadi. Shuning uchun bu yerda vazifa **daraxtga** bo'linadi va har bir barg
(leaf) — **bitta fayl** — **yangi, toza sessiyada** yoziladi.

MVP steki: **Python + FastAPI + SQLAlchemy 2 + Pydantic v2 (SQLite)**.

## Qanday ishlaydi

```
so'rov ("User va Lesson uchun CRUD")
   │
   ▼  1. analyze   (1 ta LLM chaqiruv, JSON schema bilan)
contracts.json  ← entity, maydon tiplari, id tipi, fayllar, har fayl nimani e'lon qilishi shart
   │
   ▼  2. split     (har tugun uchun alohida sessiya, dinamik chuqurlik)
tree.json       root → guruhlar → … → leaf (1 fayl)
   │
   ▼  3. execute   (har leaf = 1 yangi sessiya, faqat o'ziga kerakli kontrakt bo'lagi)
project/app/…   har fayldan keyin uning haqiqiy API'si (ast) contracts.json ga yoziladi
   │
   ▼  4. verify + fix
sintaksis → import → CRUD smoke test (pytest) → xato faylga bitta fix-sessiya → qayta tekshiruv
```

### Daraxt dinamik
Tugunda bitta fayl qolsa — u leaf. Ko'p fayl bo'lsa model uni 2–6 guruhga bo'ladi va har
guruh o'z navbatida yana bo'linadi. Katta loyiha chuqurroq, kichigi sayozroq bo'ladi.
Model javobi tekshiriladi (har fayl roppa-rosa bir guruhda, noma'lum yo'llar tashlanadi,
unutilganlari "remaining" ga qo'shiladi). Javob yaroqsiz bo'lsa yoki `--max-depth` ga
yetilsa — deterministik bo'linish ishlatiladi, shuning uchun reja har doim tugaydi.

### Long / Integer muammosi qanday yopilgan
* Tiplar abstrakt lug'atga keltiriladi: `Long`, `Integer`, `bigint` → `int`; `String`, `text` → `str`.
* `id` ni model tanlamaydi: butun loyiha uchun bitta `int`.
* Har leaf o'zi bog'liq fayllarning **reja emas, haqiqiy** imzolarini ko'radi
  (`ast` bilan koddan o'qib olinadi).
* Fayl qabul qilinishidan oldin statik tekshiruv: sintaksis, majburiy nomlar bormi,
  importlar faqat ruxsat etilgan modullardanmi, import qilingan nom haqiqatan bormi
  (`UserModel does not exist in app.models.user (it defines: User)`). Xato bo'lsa — xato
  matni bilan yangi sessiya.
* Oxirida haqiqiy import va pytest; xato traceback bo'yicha aybdor faylga yo'naltiriladi.

### LLM'ga nima qoldirilgan, nima qoldirilmagan
Kichik model zaif bo'lgan joylar deterministik: fayl joylashuvi, fayllararo bog'liqlik,
har fayldagi majburiy nomlar, `database.py`, `__init__.py`, test fayli. Modelga qoladi:
so'rovdan entity/maydonlarni ajratish, daraxtni guruhlash va **har bir faylning kodi**.

## O'rnatish (4 GB kartali noutbukda)

1. Ollama: https://ollama.com/download , keyin:
   ```powershell
   ollama pull qwen2.5-coder:3b
   ```
2. Python 3.10+ kerak. Repo va muhit:
   ```powershell
   git clone <repo-url> tree-orchestrator
   ```
   ```powershell
   cd tree-orchestrator; python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Tekshirish:
   ```powershell
   .\.venv\Scripts\python.exe -m orchestrator doctor
   ```

Orkestratorning o'zi faqat standart kutubxona bilan ishlaydi; `requirements.txt` dagi
paketlar generatsiya qilingan loyihani tekshirish (import + pytest) uchun.

## Ishlatish

Avval reja (daraxt va kontraktni ko'rib chiqish uchun):
```powershell
.\.venv\Scripts\python.exe -m orchestrator plan "School API: User (email unique, full_name, age optional) and Lesson (title, duration_minutes, published)" -o runs/school
```
`runs/school/workflow/contracts.json` va `tree.json` ni ko'rib, kerak bo'lsa qo'lda tuzating. Keyin:
```powershell
.\.venv\Scripts\python.exe -m orchestrator build -o runs/school
```
Yoki bir yo'la: `run "<so'rov>" -o runs/x`. Holat: `status -o runs/x`.

Jarayon to'xtasa (Ctrl+C, quvvat) — `build` qolgan joyidan davom etadi: bajarilgan
leaf'lar qayta yozilmaydi.

Foydali opsiyalar: `--model qwen2.5-coder:7b`, `--num-ctx 4096`, `--max-output 2048`,
`--max-depth 5`, `--fix-rounds 8`, `--python <generatsiya qilingan loyihani tekshiradigan python>`.

Har bir LLM chaqiruvi (prompt, javob, token soni, vaqt) `runs/<x>/workflow/logs/` ga yoziladi —
model qayerda adashganini shu yerdan ko'rasiz.

## Natija

```
runs/school/
  workflow/tree.json        daraxt va har tugun holati
  workflow/contracts.json   kontraktlar (reja + haqiqiy API)
  workflow/logs/            har sessiya logi
  project/                  tayyor FastAPI loyiha
    app/models|schemas|crud|routers/<entity>.py, app/main.py, app/database.py
    tests/test_crud_smoke.py
```
Ishga tushirish: `cd runs/school/project; python -m uvicorn app.main:app --reload`.

## Testlar

GPU'siz, "soxta Qwen" bilan butun zanjir sinaladi — shu jumladan kichik modelga xos
xatolar (noto'g'ri import nomi → statik tekshiruv → qayta urinish; DELETE da 404 yo'q →
smoke test → fix-sessiya):
```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Hozircha yo'q (keyingi qadamlar)
* Haqiqiy Qwen bilan sinov hali o'tkazilmagan — birinchi navbatdagi ish.
* Entity'lar orasida foreign key / relationship (hozir `user_id: int` oddiy ustun).
* Auth/JWT kabi qo'shimcha modullar rejalashtiriladi (`extras`), lekin faqat import bilan
  tekshiriladi, smoke test ularni qamramaydi; CRUD yo'llari himoyalanmagan.
* Bitta juda katta faylni bir nechta leaf'ga bo'lish (hozir eng kichik birlik — fayl).
* Boshqa steklar (Spring Boot, microservice + docker compose) — `orchestrator/stacks/` ga
  yangi profil sifatida.
* Hermes Agent ulanmagan: u kamida 64K kontekst talab qiladi, bu dizayn esa 4–8K sessiyalarga qurilgan.
