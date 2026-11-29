# دليل التثبيت على Windows

لجهاز: **RTX 3070 (8 جيجا) + 32 جيجا رام + Windows**.

الدليل جزئين:
- **الجزء أ:** مشروعنا + الذكاء الاصطناعي المحلي (Ollama). سهل، تقريبًا 30 دقيقة.
- **الجزء ب:** Isaac Sim + Isaac Lab. أثقل، ممكن ياخذ 1-3 ساعات (تحميل كبير).

> ⚠️ أوامر Isaac Sim و Isaac Lab تتغيّر من إصدار لإصدار. هذا الدليل مكتوب على
> **Isaac Sim 6.2 + Python 3.12** (نوفمبر 2026). إذا أمر ما اشتغل، ارجع للصفحة
> الرسمية (الروابط تحت) وقلّي وش طلع لك.

---

## قبل ما تبدأ (مهم)

1. **Windows 11.** إصدارات Isaac Sim 6.x ما تدعم Windows 10. اكتب `winver` في قائمة ابدأ وشوف إصدارك.
2. **حدّث تعريف كرت الشاشة** من تطبيق NVIDIA App (اختر *Studio* أو أحدث تعريف رسمي).
3. **مساحة فاضية ~100 جيجا** على الهارديسك (يفضّل SSD).
4. **فعّل المسارات الطويلة** (Isaac Sim يحتاجها). افتح **PowerShell كمسؤول** (Run as administrator) واكتب:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

ثم أعد تشغيل الجهاز.

5. ثبّت هذي البرامج:
   - **Git:** https://git-scm.com/download/win
   - **Python 3.12:** https://www.python.org/downloads/ ← وقت التثبيت **علّم على "Add python.exe to PATH"**

تأكد إنها انثبتت. افتح **PowerShell** عادي واكتب:

```powershell
py -3.12 --version
git --version
```

---

## الجزء أ: مشروعنا + Ollama

### 1. نزّل المشروع

```powershell
cd $HOME
git clone https://github.com/Vx7xz/neural-robot.git
cd neural-robot
git checkout claude/charming-wright-wi0fzy
```

### 2. سوّ بيئة بايثون وثبّت المكتبات

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> إذا طلع خطأ "running scripts is disabled"، اكتب هذا مرة وحدة ثم أعد أمر التفعيل:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 3. تأكد إن كل شي شغّال

```powershell
python -m pytest -q
```

لازم يطلع **20 passed**.

### 4. ثبّت Ollama (الذكاء الاصطناعي المحلي)

- نزّله من https://ollama.com/download وثبّته.
- نزّل الموديل (تقريبًا 5 جيجا):

```powershell
ollama pull qwen2.5-coder:7b
```

### 5. جرّب المعلّم الحقيقي

تأكد إن الموديل يرد:

```powershell
python -m neural_robot check-llm --model qwen2.5-coder:7b
```

لازم يطلع لك كود بايثون فيه `def compute_reward`.

بعدين شغّل الحلقة كاملة (تقريبًا 10-20 دقيقة):

```powershell
python -m neural_robot evolve --model qwen2.5-coder:7b --rounds 2 --candidates 4 --budget 40000
```

**أرسل لي آخر جزء من النتيجة** (فيه `"best"`)، وكمان ملف `summary.json` من مجلد `runs`.

---

## الجزء ب: Isaac Sim + Isaac Lab

نسوي له **بيئة بايثون منفصلة** عن مشروعنا (عشان ما تتعارض المكتبات).

### 1. بيئة جديدة

```powershell
cd $HOME
py -3.12 -m venv isaac-env
isaac-env\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. ثبّت Isaac Sim (تحميل كبير، اصبر)

```powershell
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

> إذا ما لقى الإصدار، شوف رقم الإصدار الصحيح في صفحة التثبيت الرسمية.

### 3. أول تشغيل (يفتح الواجهة ثلاثية الأبعاد)

```powershell
isaacsim
```

- بيسألك توافق على الترخيص (EULA). اكتب `Yes`.
- **أول مرة بطيء جدًا** (ممكن 10-20 دقيقة) لأنه يجهّز الرسوميات. لا تقفله.
- لو فتحت النافذة وشفت عالم ثلاثي الأبعاد، **مبروك 🎉** Isaac Sim شغّال.

### 4. ثبّت Isaac Lab

```powershell
cd $HOME
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
.\isaaclab.bat --install
```

### 5. أول روبوت يتعلّم 🤖

تدريب Cartpole بدون نافذة (`--headless`، أسرع وأخف على كرتك):

```powershell
.\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\train.py --task Isaac-Cartpole-v0 --headless
```

بعد ما يخلص، **شوف الروبوت اللي اتعلّم** بالواجهة:

```powershell
.\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\play.py --task Isaac-Cartpole-v0 --num_envs 16
```

### 6. روبوت يمشي 🐜

```powershell
.\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\train.py --task Isaac-Ant-v0 --headless --num_envs 1024
```

---

## مشاكل شائعة

| المشكلة | الحل |
|---|---|
| **Out of memory** (الذاكرة خلصت) | قلّل `--num_envs` (جرّب 512 أو 256). وتأكد إن Ollama مو ماسك الكرت: `ollama stop qwen2.5-coder:7b` |
| أول تشغيل واقف/بطيء | طبيعي، يجهّز الرسوميات. انتظر 20 دقيقة |
| خطأ فيه "path too long" | ارجع لخطوة "فعّل المسارات الطويلة" وأعد تشغيل الجهاز |
| `isaacsim` أمر غير معروف | تأكد إن البيئة `isaac-env` مفعّلة (يطلع `(isaac-env)` قبل السطر) |
| أمر `train.py` ما لقى الملف | المسار تغيّر في إصدار Isaac Lab حقك. شوف مجلد `scripts\reinforcement_learning` |

---

## الروابط الرسمية

- متطلبات Isaac Sim: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html
- تثبيت Isaac Lab: https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html
- تثبيت Isaac Sim بـ pip: https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html
