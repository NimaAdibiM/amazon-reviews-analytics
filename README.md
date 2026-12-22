# داده‌ها، آموزش و بازاجرا

این پوشه کل اجرای فاز سوم (تقسیم، آماده‌سازی، مدل‌سازی، ارزیابی و شواهد) را نگهداری می‌کند. E5 فقط در مسیر text_embeddings/e5 قرار دارد. نتایج و قفل اجرای ثبت‌شده بدون تغییر حفظ شده‌اند؛ تغییر مسیرهای کد و نسخهٔ اصلی فایل‌های دارای هش در audit/layout_migration.json و audit/recorded_code ثبت شده‌اند.

## ۱. پیش‌نیازها و منبع داده

منبع رسمی: [Amazon Reviews’23](https://amazon-reviews-2023.github.io/). دادهٔ ورودی از زیرمجموعه‌های نقد چهار دستهٔ پروژه در فاز دوم ساخته شده است؛ دادهٔ metadata یا قیمت فعلی وارد مدل نشده است.

پوشهٔ `phase 2` متعلق به فاز پیشین است و لازم است در همان ریشهٔ پروژه، کنار `phase 3` موجود باشد. برای بازاجرا، فایل‌های دقیق اجرای فاز دوم باید در این مسیرها قرار گیرند:

- `phase 2/output/features.csv.gz`
- `phase 2/output/feature_contract.json`
- `phase 2/output/labels.csv.gz`
- `phase 2/output/manifest.json`
- `phase 2/output/review_stage/<category>/reviews_cohort.jsonl` برای هر چهار دسته
- `phase 3/text_embeddings/e5/output/e5_embeddings_full.zip`، فایل 730803978 بایتی با SHA-256 `4d95b58a367e1568c74d70c756e74dc4bb8e8b6e34726498b619e31f5411e40c`.

در آرشیو محلی پیشین `Phase3_Results_and_Inputs.zip`، ورودی‌های فاز دوم در مسیر `phase 2/output` و آرشیو E5 در مسیر قدیمی `phase 3/e5_run/output` وجود دارند؛ فایل ZIP را در مسیر جدید text_embeddings/e5/output قرار دهید. نسخهٔ دقیق آرشیو E5 را از خروجی استخراج ذخیره‌شدهٔ پروژه استفاده کنید؛ نام یکسان کافی نیست. هش فایل‌های فاز دوم و امبدینگ در `preprocessing/evidence/complete.json`، مانیفست E5 و مانیفست فاز دوم قابل کنترل است. حدود ۲ تا ۳ گیگابایت فضای موقت اضافی برای ماتریس‌ها در نظر بگیرید. داده‌ها و cache حجیم در GitHub منتشر نمی‌شوند. برای بازساخت کامل split از صفر علاوه بر فایل‌های بالا، فایل‌های دیگر ثبت‌شده در manifest فاز دوم (از جمله `run_summary.json` و `text_documents.csv.gz`) و شواهد کوچک `data_split/sources/` لازم‌اند. کد ساخت split و خروجی تقسیم قطعی در بسته موجودند.

## ۲. استخراج متن (در صورت نیاز)

مدل ثابت `intfloat/multilingual-e5-small` با شناسهٔ نسخه `614241f622f53c4eeff9890bdc4f31cfecc418b3`؛ [صفحهٔ مدل](https://huggingface.co/intfloat/multilingual-e5-small). استخراج روی پنج نقد اول هر محصول، عنوان و بدنه، با پیشوند `query:` است. متن‌های بلند به قطعه‌های توکنی با وزن تعداد توکن تبدیل می‌شوند؛ میانگین بردار نقدهای دارای متن و سپس نرمال‌سازی L2 تولید می‌شود. متن کاملاً غایب بردار صفر دارد. بذر ۴۲، بردار ۳۸۴بعدی و ۲۵۵ shard. 
فایل‌های `text_embeddings/e5/extract_e5.py` و `package_e5.py` با نسخه‌های ثبت‌شده در `requirements-e5.txt`، کد و هویت مدل فاز دوم (`phase 2/GitHub_Handoff/repo_files/reports/phase2_evidence/MODEL_IDENTITIES.json`) به استخراج مجدد کمک می‌کنند؛ برای آرشیو اصلی نیازی به این مرحله نیست. بسته‌بندیِ مجدد ممکن است حتی با بردارهای یکسان SHA متفاوت بسازد؛ کد اصلی عمداً آرشیو دقیق را الزام می‌کند.

از ریشهٔ پروژه (مثال، مسیر مدل محلی خود را جایگزین کنید):

```sh
python "phase 3/text_embeddings/e5/extract_e5.py" --phase2 "phase 2" --assignments "phase 3/data_split/assignments.csv.gz" --model-dir "<local-model-dir>" --output "phase 3/text_embeddings/e5/output/shards" --scope all --device cpu
python "phase 3/text_embeddings/e5/package_e5.py" --output "phase 3/text_embeddings/e5/output/shards" --assignments "phase 3/data_split/assignments.csv.gz" --archive "phase 3/text_embeddings/e5/output/e5_embeddings_full.zip"
```

## ۳. بررسی و بازپخش اجرای ثبت‌شده

از مدل‌های joblib فقط در صورت اعتماد به منشأ فایل استفاده کنید. مدل‌های تثبیت‌شده تحت Python 3.12.12، macOS arm64، نسخه‌های دقیق `requirements.txt` و کتابخانه‌های ثبت‌شده در `results/training/training_identity.json` آموزش دیده‌اند؛ کد بازپخش تطابق محیط و هش تمام اجزا را سخت‌گیرانه بررسی می‌کند. اجرای دقیق بیت‌به‌بیت روی ویندوز یا سیستم متفاوت تضمین نمی‌شود.

در ریشهٔ پروژه، پس از نصب محیط سازگار:

```sh
python "phase 3/audit/verify_archive.py"
python "phase 3/preprocessing/rebuild_cache.py"
python "phase 3/03_predict_test.py"
python "phase 3/04_evaluate_verify_report.py"
```

`preprocessing/rebuild_cache.py` ماتریس‌های حذف‌شده از مخزن را در پوشهٔ موقت می‌سازد و فقط اگر تمام فایل‌های schema و هش ماتریس‌های تولیدی با اجرای ثبت‌شده سازگار باشند، cache را نصب می‌کند؛ فایل‌های اصلی و نتایج تثبیت‌شده را عوض نمی‌کند. به‌جای بازسازی، می‌توانید فایل‌های دقیق آرشیو جداگانهٔ `Phase3_E5_Matrices.zip` را از پیشوند قدیمی `phase 3/e5_delivery/step2/cache/` به مسیر جدید `phase 3/preprocessing/cache/` منتقل کنید (ساختار دسته/تقسیم را حفظ کنید). در مرحلهٔ `01_prepare_inputs.py` هش هر ۳۶ ماتریس و فایل کلید با schema اصلی کنترل می‌شود.

اگر فقط قصد کنترل فایل‌های بسته را دارید، مرحلهٔ اول به داده‌های حجیم و بارگذاری joblib نیاز ندارد. با آرگومان `--source "phase 2/output"`، همان ابزار ۱۵۶ ردیف benchmark را از برچسب‌های اصلی نیز بازحساب می‌کند. رسیدهای بازپخش قدیمی تنها نمایانگر اجرای ثبت‌شده‌اند، نه بازپخش تازهٔ رایانهٔ کاربر.

## ۴. آموزش مجدد مستقل

در **یک کپی مجزا** از پروژه، پوشه‌های `preprocessing/cache/`، `preprocessing/evidence/`، `results/training/` (شامل freeze_lock.json) و `results/evaluation/` را از همان کپی بردارید و دایرکتوری‌های خالی `preprocessing/evidence/` و `results/evaluation/` را ایجاد کنید. نسخهٔ اصلی و فایل‌های تحویل را دست‌نخورده نگه دارید. داده‌های دقیق بخش ۱ همچنان الزامی‌اند.

```sh
python "phase 3/01_prepare_inputs.py"
python "phase 3/02_train_freeze.py"
python "phase 3/03_predict_test.py"
python "phase 3/04_evaluate_verify_report.py"
```

در گام آموزش، دو worker پیش‌فرض است. در حافظهٔ محدود، در کپی اجرای مستقل worker را به ۱ تغییر دهید. جست‌وجو و معیار توقف از `training/models.py` خوانده می‌شوند: بذر ۴۲، ۸ نامزد به‌ازای هر ترکیب دسته/خانواده/بازو، حداقل تغییر 10^-4؛ انتخاب بر اساس MAE اعتبارسنجی پس از clipping. ابتدا انتخاب و قفل، سپس پیش‌بینی آزمون. با محیط متفاوت انتظار تطابق عددی تا حد معقول وجود دارد، نه ضمانت بازپخش دقیق اجرای قفل‌شده.

آزمون نرم‌افزاری مصنوعی (از پوشهٔ `phase 3`):

```sh
python -m unittest discover -s tests -v
```

این آزمون کوچک جای اجرای آموزش واقعی نیست. فایل `audit/tests.txt` خروجی آزمون‌های اجرای ثبت‌شده را نگه می‌دارد. `audit/recheck_tests.txt` نتیجهٔ اجرای دوبارهٔ ۱۱ آزمون و `audit/rescore_receipt.json` تطابق هر هفت جدول ارزیابی با بازمحاسبه از پیش‌بینی‌های ثبت‌شده و برچسب‌ها را مستند می‌کند. فایل `audit/e5_check_receipt.json` کنترل مجدد تمام بردارها و تطابق آن‌ها با فاز دوم را ثبت می‌کند. بازپخش تمام مدل‌های تثبیت‌شده در محیط دوم انجام نشده است. در بازسازمان‌دهی جدید ۱۵ آزمون (۱۱ آزمون اصلی و ۴ آزمون اصالت مهاجرت مسیر)، تطبیق ۱۵۶ ردیف benchmark و کنترل واقعی ۳۶ فایل cache و چهار schema انجام شد؛ رسید در audit/layout_validation.txt است. فایل‌های نتیجه و PDF تغییر نکرده‌اند.

## ۵. فایل‌های نتیجه

`results/evaluation/benchmark.csv`: همهٔ خانواده‌ها و بازوها، پیش‌بینی خام/محدودشده، دسته‌ها و میانگین‌ها.  
`mae_intervals.csv`، `paired_gains.csv`، `category_contrasts.csv`: عدم‌قطعیت ۲۰۰۰ bootstrap جفت‌شدهٔ والدها، اثر افزودن متن و مقایسهٔ بین‌دسته‌ای.  
`error_groups.csv` و `error_examples.csv`: زیرگروه‌ها و نمونه‌های شکست.  
`sensitivity_excluding_exposed.csv`: بررسی حساسیت با حذف ۱۴ والد آزمون که قبلاً در بررسی اکتشافی دیده شده بودند.  
`validation_trials.csv` و `selected_models.csv`: همهٔ ۳۵۲ نامزد و ۴۴ انتخاب.
`results/training/checkpoints/`: ۵۲ انتخاب (۴۴ مدل آموزش‌دیده و هشت baseline)، ۳۵۲ رسید نامزد و فقط ۴۴ مدل منتخب. 
`audit/prior_tfidf_svd/`: جدول‌های منتخب آزمایش تاریخی برای مستند کردن اینکه آزمون E5 مستقل از آزمون قبلی نیست؛ نتایج اصلی گزارش E5 هستند و تکرار کامل آن اجرای تاریخی در این بسته لازم نیست.
مسیرهای شخصی رایانهٔ اجرا در رسیدهای قابل انتشار به‌صورت محدود بی‌نام شده‌اند؛ `audit/receipt_redactions.json` هش‌های قبل و بعد را ثبت می‌کند. فایل‌های قفل، هویت آموزش، مدل‌های منتخب، پیش‌بینی‌ها و جدول‌های عددی بدون تغییر باقی مانده‌اند.
