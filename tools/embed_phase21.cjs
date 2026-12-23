// Keep the Colab-only Phase 21 section identical to its standalone source.
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const file = path.join(root, 'ColonCancer_Implementation.ipynb');
const notebook = JSON.parse(fs.readFileSync(file, 'utf8'));
const lines = text => text.match(/.*\n|.+$/g) || [];
const markdown = `# Phase 21 — Histopathology preprocessing and paired multiscale views

**شغّل القسم 1 لربط Drive، ثم خلايا Phase 21 أدناه فقط. لا تستخدم Run all ولا تعِد تشغيل التدقيق أو التقسيم أو Phase 17.** التنفيذ الحقيقي على Colab فقط، والاختبارات المحلية مصطنعة. لا GPU أو HF_TOKEN أو تحميل أوزان مطلوب في هذا القسم.

المسارات صريحة ومثبتة: التقسيم run_4c32abb959757b67، إعدادات المعالجة v1.1_20261223T155112310981Z، مراجعة review_v1.0_20261223T175037484602Z، رقع patches_v1.0_20261223T185220741645Z، وتدقيق NORM الذي أكدت وجوده على Drive: Results/CRC_VAL_NORM_Audit/audit_v1.0_20261223T213357030367Z. أي ملف مفقود أو بصمة مختلفة يوقف التنفيذ؛ لا اختيار تلقائي لأحدث تشغيل.

**النطاق المسموح حاليًا:** صور الدرجات الثلاث الـ1,899 ذات التقسيم الثابت. يُنتظر بعد التشغيل الناجح توليد 1,899 صورة global كاملة المجال وربطها بـ30,398 local موجودة من Phase 17. هذه أعداد متوقعة من السجلات، وليست ادعاءً بأن Phase 21 تم تشغيلها. local لا تُنسخ أو تُقتطع من جديد؛ تُراجع ملفاتها وبكسلاتها وإحداثياتها مقابل أصل الصورة نفسه، ثم تشير إليها القوائم بمسار Phase 17 الصريح.

**نوعا العرض وليسا صورة واحدة اعتباطية لكل دور:** global واحدة لكل أصل + كامل حقيبة نوافذ local المعتمدة (224/224، keep_all، تثبيت الحواف). كل صف paired يربط global مع local من نفس الأصل والبصمة والتقسيم؛ لا pairing بين صور مختلفة أو تكبيرات غير مسجلة مكانيًا.

الـglobal هي RGB PNG: توضع الصورة كاملة على canvas مربع أبيض ثم تُصغّر إلى حجم UNI2-h المحفوظ باستخدام interpolation المحفوظ. لا قص للنسيج، لا تشويه نسبة الأبعاد، ولا تكبير رقمي لمصدر صغير. ملفات العرض ليست tensors normalized ولا يُدّعى تطابق هندستها مع timm eval؛ تُحفظ إعدادات mean/std/crop الرسمية للمراجعة في المرحلة اللاحقة لتجنب قص أو resizing ثانٍ صامت. القيم RGB الأصلية للـlocal تبقى كما هي.

**تطبيع الصبغة مُعطّل:** لا يوجد مرجع تدريب مُعتمد أو مقارنة أصل/مطبع تثبت حفظ النوى والنسيج، ولذلك لا تُنشأ صور مطبعة ولا يُخترع مرجع أو معاملات. تفعيل APPLY_STAIN_NORMALIZATION يوقف العملية برسالة واضحة. اتساق فك الترميز والهندسة لا يثبت إزالة انحياز المصدر أو تحسن جودة الميزات أو التصنيف.

**Normal لا تُوزع تلقائيًا:** تُحفظ الصور الثماني CRC-HGD Normal و740 NORM مرشحة وصورة الجودة المحجوزة في سجل المصدر، دون train/validation/test أو أزواج مصطنعة. الرقع الخارجية أصلًا 224×224 ولا يخلق تكبيرها دقة بصرية جديدة. Mixed يبقى خارج Normal النقية. source IDs وهوية المجموعة والبصمات محفوظة؛ لا تُخترع هويات مرضى أو MPP أو اعتماد نسيجي.

الصورة المحلية الأصلية تحافظ على عينات رقمية أكثر من الـglobal المصغّرة، لكنها لا تضيف دقة بصرية ولا تثبت كفاية تفاصيل الخلايا/النوى. تُسجل التكبيرات 4x/10x/20x/40x كعامل تجريبي لاحق مع إبقاء ambiguous/unknown؛ لا تُعاملها كصور لنفس الموضع المسجّل.

المخرجات الجديدة تحت Results/Phase21_Preprocessing_Multiscale/views_v1.0_UTC/. افتح source_harmonization_report.md وexecution_status.json وpreprocessing_qc_report.csv وmultiscale_visual_review/. أوراق Normal تعرض الأصل مع خانات BLOCKED بدل global/local غير مسموحتين. تُنسخ ورقة التدقيق الخارجي القديمة للعرض فقط. المراجعة السريرية تظل معلّقة.

**COMPLETE.json لن يُكتب مع استمرار حظر توليد Normal؛ النجاح التقني لنطاق الدرجات محفوظ منفصلًا في execution_status.json.** لا تطبيع اختياري مُعتمد، ولا إثبات optical resolution أو صلاحية أربع فئات. أي فشل تقني يسجل في errors.csv ويوقف النجاح. كل تشغيل ينشئ مجلدًا جديدًا ولا يكتب فوق تجربة سابقة.

**STOP بعد هذا القسم. لا أوزان، embeddings، Cross-Attention، MLP، augmentation، تعديل تقسيم أو تقييم أداء.**
`;
const setup = `%pip -q install "Pillow==13.0.0"

from pathlib import Path
P21_PROJECT = Path("/content/drive/MyDrive/ColonCancer_Research")
P21_NORM_AUDIT = P21_PROJECT / "Results/CRC_VAL_NORM_Audit/audit_v1.0_20261223T213357030367Z"
P21_APPLY_STAIN_NORMALIZATION = False  # No validated reference/QC approval exists.

# If Pillow was replaced while already imported, restart the runtime and run sections 1 and 21 only.
`;
const run = `P21_RUN = run_phase21(P21_PROJECT, P21_NORM_AUDIT,
                         apply_stain_normalization=P21_APPLY_STAIN_NORMALIZATION)
print("Phase 21 output:", P21_RUN)
print((P21_RUN / "source_harmonization_report.md").read_text(encoding="utf-8"))
print("STOP — inspect technical QC and blocked Normal operations; no subsequent phase.")
`;
notebook.cells = notebook.cells.filter(c => !c.metadata?.phase21_generated);
function cell(type, text, id) {
  return {cell_type:type, id, metadata:{phase21_generated:true},
          ...(type==='code'?{execution_count:null,outputs:[]}:{}), source:lines(text)};
}
notebook.cells.push(cell('markdown',markdown,'phase21-scope-and-scientific-stops'));
notebook.cells.push(cell('code',setup,'phase21-colab-setup'));
notebook.cells.push(cell('code',fs.readFileSync(path.join(root,'phase21_multiscale.py'),'utf8'),'phase21-implementation'));
notebook.cells.push(cell('code',run,'phase21-run-and-stop'));
fs.writeFileSync(file,JSON.stringify(notebook,null,2)+'\n');
console.log(`Notebook updated: ${notebook.cells.length} cells; Phase 21 embedded.`);
