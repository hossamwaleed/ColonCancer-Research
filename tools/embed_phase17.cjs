// Keep the standalone implementation and Colab section identical.
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const notebookPath = path.join(root, 'ColonCancer_Implementation.ipynb');
const notebook = JSON.parse(fs.readFileSync(notebookPath, 'utf8'));
const source = fs.readFileSync(path.join(root, 'phase17_patches.py'), 'utf8');
const implementation = source.split('\nif __name__ == "__main__":')[0] + '\n';
const lines = text => text.match(/.*\n|.+$/g) || [];
const markdown = `# 17. توليد الرقع الفعلي وضبط الجودة — السياسة المعتمدة

اعتمد المستخدم صراحةً بتاريخ 2026-12-23: native 224×224، stride 224، keep_all، تثبيت آخر نافذة عند الحافة، وحشوة بيضاء فقط عندما يكون أحد أبعاد المصدر أقل من 224. الرقع والإحداثيات والمعرّفات مشتركة بين UNI2-h وVirchow2.

**شغّل القسم 1 لربط Drive ثم هذا القسم فقط. لا تستخدم Run all ولا تعِد تشغيل المقارنات أو preprocessing.** هذا القسم مستقل عن متغيرات المراحل السابقة، ويقرأ نتائج التقسيم والمراجعة المحفوظة بالمسارات المثبتة أدناه. يمكن تعديل مسارات PG17 فقط لتشغيل نسخ محلية موثقة البصمات.

تُحفظ PNG RGB بلا فقد أو تغيير حجم، مع جميع أعمدة مصدر الصورة الأصلية. لا يوجد ترشيح خلفية أو حذف أجزاء صغيرة. تُسجل إحداثيات xyxy الأصلية والحواف المتداخلة والحشوة على اليمين/الأسفل ومعرّفات الرقع وبصمات الملفات والبكسلات. قوائم النموذجين متطابقة حرفيًا وتشير إلى نفس الملفات؛ المسارات فيها نسبية إلى مجلد تشغيل Phase 17، ولا تُطبق معالجة المشفرات في هذه المرحلة.

تُطابق بصمة COMPLETE.json للتقسيم مع مراجعة Phase 16، ثم جميع قوائم التقسيم مع بصماتها. تحفظ القوائم والـlabels والتكبيرات كما هي. تُطبق السياسة الثابتة على التدريب والتحقق والاختبار دون إعادة اختيارها باستخدام الأقسام المحجوزة. لا يتم تحميل أوزان أو استدعاء encoder أو استخراج ميزات أو تدريب مصنفات.

**QC شامل:** إعادة فتح كل PNG وفحصه بكسلًا ببكسل مقابل المصدر، والتحقق المستقل من بياض الحشوة والتغطية وإعادة تركيب كل صورة كاملة، وتطابق الأعداد مع Phase 16 للتدريب، وعدم تداخل مجموعات المصدر بين الأقسام، وثبات البصمات والأصول بعد التوليد. تُسجل فروق mtime الناتجة عن نسخ البيانات دون تغيير قيم provenance الأصلية. الحالات اللونية غير المدعومة تفشل صراحةً ولا تُسقط أي صورة من التقسيم.

كل تشغيل يكتب إلى مجلد جديد مستقل. COMPLETE.json لا يُكتب عند أي فشل. راجع qc_report.md وqc_report.json وsource_qc.csv وerrors.csv وsplit_class_magnification_summary.csv وpatch_manifest.csv. تحقق من البصمات باستخدام output_hashes.json. قد تتطابق بكسلات بعض رقع الخلفية؛ تُسجل هذه المجموعات دون حذف أو تعديل التقسيم.

**توقف بعد نجاح Phase 17. لا توجد مراحل تالية في هذا القسم.**
`;
const config = `from pathlib import Path

# Exact saved runs reviewed and approved; no automatic newest-run selection.
PG17_RESULTS = Path("/content/drive/MyDrive/ColonCancer_Research/Results")
PG17_SPLIT = PG17_RESULTS / "Dataset_Splits/run_4c32abb959757b67"
PG17_REVIEW = PG17_RESULTS / "Patch_Policy_Review/review_v1.0_20261223T175037484602Z"
PG17_PREPROCESS = PG17_RESULTS / "Preprocessing/v1.1_20261223T155112310981Z"
PG17_OUTPUT_ROOT = PG17_RESULTS / "Patch_Generation"

# Read the actual dataset root recorded by completed preprocessing; do not guess it.
PG17_PREPROCESS_CONFIG = PG17_PREPROCESS / "preprocessing_config.json"
PG17_REVIEW_INPUTS = read_json(PG17_REVIEW / "integrity_report.json")["input_fingerprints_sha256"]
require(digest_file(PG17_PREPROCESS_CONFIG) == PG17_REVIEW_INPUTS.get(str(PG17_PREPROCESS_CONFIG)),
        "Saved preprocessing configuration differs from the reviewed Drive run")
PG17_DATASET = Path(read_json(PG17_PREPROCESS_CONFIG)["dataset_path"])

PG17_RUN = run_phase17(PG17_DATASET, PG17_SPLIT, PG17_REVIEW, PG17_OUTPUT_ROOT)
print("Completed Phase 17:", PG17_RUN)
print((PG17_RUN / "qc_report.md").read_text(encoding="utf-8"))
print("STOP — Phase 17 only; no features, weights, classifiers or subsequent phases.")
`;
notebook.cells = notebook.cells.filter(cell => !cell.metadata?.phase17_generated);
const makeCell = (type, text, id) => ({
  cell_type: type, id, metadata: {phase17_generated: true},
  ...(type === 'code' ? {execution_count: null, outputs: []} : {}),
  source: lines(text)
});
notebook.cells.push(makeCell('markdown', markdown, 'phase17-approved-policy'));
notebook.cells.push(makeCell('code', implementation, 'phase17-implementation'));
notebook.cells.push(makeCell('code', config, 'phase17-run-and-stop'));
fs.writeFileSync(notebookPath, JSON.stringify(notebook, null, 2) + '\n');
console.log(`Updated notebook: ${notebook.cells.length} cells; Phase 17 implementation embedded.`);
