// Embed the audit as an independent Colab section, preserving historical cells.
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const file = path.join(root, 'ColonCancer_Implementation.ipynb');
const nb = JSON.parse(fs.readFileSync(file, 'utf8'));
const lines = text => text.match(/.*\n|.+$/g) || [];
const markdown = `# Four-class expansion — A1: Normal audit and provisional registry

**الهدف الحالي أربع فئات: Normal وGrade 1 وGrade 2 وGrade 3.** الأقسام السابقة ونتائج الثلاث فئات محفوظة تاريخيًا. لا تعِد تشغيل التقسيم القديم أو Phase 17 لتجربة الأربع فئات. **Phase 18 مؤجل.**

**شغّل القسم 1 لربط Drive، ثم خلايا A1 الثلاث أدناه فقط. لا تستخدم Run all.** الكود مستقل عن متغيرات المراحل السابقة؛ جميع المسارات مستمدة من ملفات المصدر المحفوظة، دون اختيار أحدث تشغيل تلقائيًا. التنفيذ الفعلي ممنوع محليًا؛ الاختبارات المحلية تستخدم صورًا مصطنعة فقط.

السجل السابق وثّق 8 صور Normal في Normal_Colon، كلها JPEG RGB 800×800، صورتان لكل تكبير 4x/10x/20x/40x. أسماء الملفات تقع في مجموعتين مرشحتين فقط، 01_Normal__1 و02_Normal__1؛ لا توجد هوية عينة/مريض موثّقة. هذه نتائج التقرير القديم، وليست ادعاءً بأن هذا التدقيق الجديد اكتمل. المحافظة على المجموعتين تمنع تمثيل Normal في ثلاثة أقسام. لا تقسّم الصور الثماني كعينات مستقلة للوصول إلى 70/15/15.

يفحص A1 سلامة Normal ومصادرها، ويضيف فحص تشابه جديدًا بين Normal وبقية الصور المسجلة. تُستخدم dHash وRGB thumbnails مع D4 داخل الذاكرة للمقارنة فقط؛ لا تُغير الأصول ولا تُنتج augmentation للتدريب. النتائج مرشحات تحتاج مراجعة، وليست إثباتًا لهوية العينة أو تشخيصًا. تتوقف الحالات غير المدعومة صراحةً.

يحفظ السجل تسميات وIDs الفئات السابقة، ويخصص ID جديدًا لـNormal. إضافة اسم Normal لا تعني الموافقة على صحة التسمية أو نقاء النسيج. Mixed_Normal_Tumoral_Colon خارج الفئات الأربع. الصلاحية التقنية منفصلة عن الأهلية المعتمدة للتقسيم. يُسجّل القسم القديم كـprevious_three_class_split؛ new_split يبقى فارغًا.

إن وُجد سجل بشري موثّق، عيّن FC_VERIFIED_METADATA لمساره. الأعمدة: relative_path، verified_label، verified_sample_id، verified_patient_id، identifier_namespace، verification_status، source_reference. لا تستنتج IDs من الأسماء. يُولد قالب فارغ للمراجعة؛ تركه فارغًا لا يمثل موافقة. وجود صفوف verified يحتاج مرجعًا فعليًا؛ تناقض التسمية لا يغيرها تلقائيًا.

مخرجات جديدة فقط تحت Results/Four_Class_Expansion/registry_audit_v1.0_UTC/. راجع audit_report.md وclass_distribution.csv وfour_class_registry.csv وimage_integrity.csv وnear_duplicate_candidates.csv وsource_provenance.csv وthree_partition_feasibility.csv وexclusions_uncertainties.csv وstage_status.json.

**AUDIT_COMPLETE.json يوثق اكتمال حساب التدقيق فقط؛ ليس اعتماد Normal أو إذنًا للتقسيم أو اكتمال التجربة. لا يُكتب COMPLETE.json للأربع فئات.** بعد حل التسميات والهوية ومراجعة جدوى المجموعات، تُنفذ مرحلة التقسيم الجديدة، ثم مراجعة المعالجة والسياسة على التدريب فقط، ثم توليد الرقع، كل منها بتشغيل مستقل. لا ينفذ هذا القسم أيًا منها ولا يحمّل أوزانًا أو يستخرج ميزات أو يدرب مصنفات.
`;
const setup = `%pip -q install Pillow numpy

from pathlib import Path
FC_PROJECT = Path("/content/drive/MyDrive/ColonCancer_Research")
FC_VERIFIED_METADATA = None  # Path to an authoritative verified CSV on Drive, if available.
`;
const run = `FC_AUDIT_RUN = run_registry_audit(FC_PROJECT, verified_metadata=FC_VERIFIED_METADATA)
print("A1 audit output:", FC_AUDIT_RUN)
print("STOP — inspect stage_status.json and audit_report.md before any new split.")
`;
nb.cells = nb.cells.filter(c => !c.metadata?.four_class_audit_generated);
function cell(type, content, id) {
  return {cell_type: type, id, metadata: {four_class_audit_generated: true},
          ...(type === 'code' ? {execution_count: null, outputs: []} : {}), source: lines(content)};
}
nb.cells.push(cell('markdown', markdown, 'four-class-a1-audit'));
nb.cells.push(cell('code', setup, 'four-class-a1-setup'));
nb.cells.push(cell('code', fs.readFileSync(path.join(root, 'four_class_registry_audit.py'), 'utf8'), 'four-class-a1-implementation'));
nb.cells.push(cell('code', run, 'four-class-a1-run-and-stop'));
fs.writeFileSync(file, JSON.stringify(nb, null, 2) + '\n');
console.log(`Notebook updated: ${nb.cells.length} cells; four-class A1 only.`);
