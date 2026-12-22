// NODE_PATH=<folder with pptxgenjs> SKILL=<pptx skill dir> node build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.env.SKILL, "scripts/apply_theme.js"));
const OUT = path.join(__dirname, "Guia_Instalacion_Plugin_ChatGPT.pptx");
const THEME = { name: "Guia plugin", headFontFace: "Calibri", bodyFontFace: "Calibri", colors: {
  dk1: "1F2A2A", lt1: "FFFFFF", dk2: "0F4C4A", lt2: "EAF3F1", accent1: "0F4C4A", accent2: "B8641A",
  accent3: "5E8C87", accent4: "B3402A", accent5: "2E7D4F", accent6: "566363", hlink: "0F4C4A", folHlink: "566363" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Guía de instalación del plugin en ChatGPT";
pres.theme = { headFontFace: "Calibri", bodyFontFace: "Calibri" };
const C = pres.SchemeColor;
const ph = (name, type, x, y, w, h, o) => ({ placeholder: { options: { name, type, x, y, w, h, margin: 0, ...o }, text: "" } });
pres.defineSlideMaster({ title: "PORTADA", background: { color: C.text2 }, objects: [
  ph("title", "title", 0.9, 2.2, 8.2, 2.0, { fontSize: 44, bold: true, color: C.background1, align: "left", valign: "bottom" }),
  ph("body", "body", 0.9, 4.5, 8.2, 0.9, { fontSize: 20, color: C.background2, align: "left", valign: "top" }) ] });
pres.defineSlideMaster({ title: "CONTENIDO", background: { color: C.background1 },
  objects: [ ph("title", "title", 0.7, 0.5, 11.9, 0.9, { fontSize: 36, bold: true, color: C.text2, align: "left", valign: "middle" }) ],
  slideNumber: { x: 12.0, y: 6.95, w: 0.65, h: 0.3, fontSize: 11, color: C.accent6, align: "right" } });

let sec;
const section = t => { sec = t; pres.addSection({ title: t }); };
const slide = (title, notes) => { const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: sec });
  s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s; };
const txt = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 18, color: C.text1, valign: "top", align: "left", ...o });
const card = (s, x, y, w, h, fill = C.background2) => s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { type: "none" } });
const num = (s, n, x, y, d = 0.6, fill = C.accent2) => s.addText(String(n), { shape: pres.ShapeType.ellipse, x, y, w: d, h: d, margin: 0, fill: { color: fill }, color: C.background1, bold: true, fontSize: d > 0.7 ? 26 : 20, align: "center", valign: "middle" });
const steps = (s, items, x, y, w, gap) => items.forEach((t, i) => { num(s, i + 1, x, y + i * gap); txt(s, t, x + 0.85, y + 0.1 + i * gap, w - 0.85, gap - 0.2, { fontSize: 20 }); });
const arrow = (s, x, y, w = 0.4) => s.addShape(pres.ShapeType.rightArrow, { x, y, w, h: 0.3, fill: { color: C.accent3 }, line: { type: "none" } });
const b = text => ({ text, options: { bold: true } });
const DOC = "Fuente de los nombres de botones: OpenAI Help Center, «Plugins in ChatGPT» (consultado el 22 de diciembre de 2026).";

section("Preparación");
{ const s = pres.addSlide({ masterName: "PORTADA", sectionTitle: sec });
  s.addText("Instale el asistente de valoración de PRODOC en ChatGPT", { placeholder: "title" });
  s.addText("Guía de instalación para usuarios\nDiciembre de 2026", { placeholder: "body" });
  s.addShape(pres.ShapeType.roundRect, { x: 9.9, y: 2.35, w: 2.4, h: 2.9, rectRadius: 0.15, fill: { color: C.background1 }, line: { type: "none" } });
  s.addShape(pres.ShapeType.downArrow, { x: 10.65, y: 2.75, w: 0.9, h: 1.15, fill: { color: C.accent2 }, line: { type: "none" } });
  txt(s, ".zip", 9.9, 4.15, 2.4, 0.7, { fontSize: 32, bold: true, color: C.text2, align: "center", valign: "middle" }); }

{ const s = slide("La instalación tiene cuatro pasos");
  [["Guarde el ZIP", "Descargue el archivo que recibió y no lo descomprima."], ["Impórtelo", "Agréguelo desde la sección Plugins de ChatGPT."],
   ["Compruébelo", "Verifique que aparece en su lista de plugins instalados."], ["Pruébelo", "Hágale una pregunta en un chat nuevo."]].forEach(([h, t], i) => {
    const x = 0.7 + i * 3.08; card(s, x, 2.0, 2.65, 3.3); num(s, i + 1, x + 0.3, 2.3, 0.8);
    txt(s, h, x + 0.3, 3.35, 2.2, 0.45, { fontSize: 22, bold: true, color: C.text2 }); txt(s, t, x + 0.3, 3.9, 2.15, 1.25);
    if (i < 3) arrow(s, x + 2.72, 3.5, 0.3); });
  txt(s, "Cada persona instala su propia copia. Si recibió más de un ZIP, repita los pasos con cada uno.", 0.7, 5.8, 11.9, 0.5); }

{ const s = slide("Antes de empezar, tenga listas tres cosas", DOC + " La importación de ZIP está documentada sólo para la versión web.");
  [["Su cuenta de ChatGPT", "Inicie sesión con la misma cuenta que usará para evaluar documentos."],
   ["Un navegador en su computador", "La importación se hace en chatgpt.com, no en la aplicación del teléfono."],
   ["El archivo ZIP", "Lo recibe directamente de quien administra el asistente. Úselo sólo si reconoce al remitente."]].forEach(([h, t], i) => {
    const y = 1.85 + i * 1.6; card(s, 0.7, y, 11.9, 1.35); num(s, i + 1, 1.0, y + 0.3, 0.75, C.accent1);
    txt(s, h, 2.1, y + 0.2, 10.1, 0.45, { fontSize: 22, bold: true, color: C.text2 }); txt(s, t, 2.1, y + 0.72, 10.1, 0.45); }); }

{ const s = slide("Confirme qué tipo de cuenta usa", "Permiso «Upload plugins»: desactivado por defecto en Enterprise según OpenAI Help Center, consultado el 22 de diciembre de 2026.");
  card(s, 0.7, 1.85, 5.75, 3.6); card(s, 6.85, 1.85, 5.75, 3.6);
  txt(s, "Cuenta personal", 1.05, 2.15, 5.05, 0.5, { fontSize: 24, bold: true, color: C.text2 });
  txt(s, "La creó usted y nadie más la administra.", 1.05, 2.8, 5.05, 0.8);
  txt(s, "Continúe con el paso 1.", 1.05, 3.95, 5.05, 0.8, { bold: true, fontSize: 20 });
  txt(s, "Cuenta de la organización", 7.2, 2.15, 5.05, 0.5, { fontSize: 24, bold: true, color: C.text2 });
  txt(s, "La administra su oficina, por ejemplo con un plan Business o Enterprise.", 7.2, 2.8, 5.05, 0.8);
  txt(s, [{ text: "Pida primero al administrador el permiso " }, b("Upload plugins"), { text: ". En Enterprise viene desactivado." }], 7.2, 3.95, 5.05, 1.2, { fontSize: 20 });
  txt(s, "Si no está seguro, consulte con el área de informática de su oficina antes de continuar.", 0.7, 5.95, 11.9, 0.5); }

section("Instalación");
{ const s = slide("Paso 1. Guarde el ZIP sin descomprimirlo");
  steps(s, ["Descargue el archivo adjunto que recibió.", "Déjelo en Descargas tal como llegó, sin abrirlo.",
    "En Mac, Safari puede descomprimirlo solo. Si ve una carpeta, descárguelo de nuevo con otro navegador."], 0.7, 2.0, 6.6, 1.35);
  const box = (y, label, ok, note) => { card(s, 7.9, y, 4.7, 1.8);
    s.addText(ok ? "Sí" : "No", { shape: pres.ShapeType.ellipse, x: 8.2, y: y + 0.45, w: 0.9, h: 0.9, margin: 0, fill: { color: ok ? C.accent5 : C.accent4 }, color: C.background1, bold: true, fontSize: 22, align: "center", valign: "middle" });
    txt(s, label, 9.4, y + 0.42, 3.0, 0.45, { fontSize: 22, bold: true }); txt(s, note, 9.4, y + 0.95, 3.0, 0.5); };
  box(2.0, "Archivo .zip", true, "Listo para importar"); box(4.2, "Carpeta", false, "Descárguelo de nuevo"); }

{ const s = slide("Paso 2. Importe el archivo en ChatGPT", DOC);
  ["chatgpt.com", "Plugins", "Add ZIP file", "Su archivo .zip"].forEach((t, i) => { const x = 0.7 + i * 3.12;
    s.addText(t, { shape: pres.ShapeType.roundRect, rectRadius: 0.1, x, y: 1.85, w: 2.54, h: 0.9, margin: 0, fill: { color: C.accent1 }, color: C.background1, bold: true, fontSize: 20, align: "center", valign: "middle" });
    if (i < 3) arrow(s, x + 2.64, 2.15, 0.38); });
  steps(s, ["Abra chatgpt.com en el navegador e inicie sesión.", [{ text: "En la barra lateral, haga clic en " }, b("Plugins"), { text: "." }],
    [{ text: "Seleccione " }, b("Add ZIP file"), { text: " y elija el archivo que guardó en el paso 1." }]], 0.7, 3.3, 11.9, 0.85);
  txt(s, "Los nombres de los botones aparecen aquí en inglés. Si usa ChatGPT en español, pueden verse traducidos.", 0.7, 6.1, 11.9, 0.5); }

{ const s = slide("Paso 3. Compruebe que quedó instalado", DOC);
  txt(s, [{ text: "En " }, b("Plugins"), { text: ", abra la lista " }, b("Installed"), { text: ". Debe aparecer el nombre del asistente que recibió:" }], 0.7, 1.75, 11.9, 0.5, { fontSize: 20 });
  [["ILO PRODOC Quality Appraisal", "Valora la calidad de un PRODOC con la rúbrica v3: 76 criterios en 5 secciones."],
   ["OIT - Diagnóstico de Atributos Específicos", "Aplica las rúbricas de participación, género o transición justa, en escala de 1 a 5."]].forEach(([h, t], i) => {
    const x = 0.7 + i * 6.15; card(s, x, 2.6, 5.75, 2.4); txt(s, h, x + 0.35, 2.85, 5.05, 0.85, { fontSize: 22, bold: true, color: C.text2 }); txt(s, t, x + 0.35, 3.8, 5.05, 1.0); });
  txt(s, [{ text: "Si ChatGPT muestra " }, b("Install plugin"), { text: " o " }, b("Connect"), { text: ", selecciónelo y complete lo que le pida antes de seguir." }], 0.7, 5.5, 11.9, 0.8, { fontSize: 20 }); }

{ const s = slide("Paso 4. Haga una prueba en un chat nuevo", DOC);
  steps(s, ["Abra un chat nuevo.", [{ text: "Seleccione " }, b("+"), { text: " y busque el nombre del plugin. También puede escribir " }, b("@"), { text: " y elegirlo." }],
    "Envíe la pregunta de prueba, sin adjuntar ningún documento."], 0.7, 2.0, 5.7, 1.35);
  s.addText("¿Qué puedes hacer y cómo empiezo?", { shape: pres.ShapeType.roundRect, rectRadius: 0.15, x: 6.9, y: 2.0, w: 5.7, h: 0.8, margin: 0, fill: { color: C.accent1 }, color: C.background1, fontSize: 20, align: "center", valign: "middle" });
  card(s, 6.9, 3.15, 5.7, 2.85); txt(s, "La respuesta debe:", 7.25, 3.4, 5.0, 0.4, { bold: true, color: C.text2, fontSize: 20 });
  txt(s, ["Presentar el asistente", "Resumir qué rúbricas o secciones evalúa", "Dar ejemplos de solicitudes", "Pedirle un solo documento .docx"].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1, paraSpaceAfter: 6 } })), 7.25, 3.95, 5.0, 1.85); }

section("Uso y soporte");
{ const s = slide("Reconozca una valoración de calidad válida");
  txt(s, "Con ILO PRODOC Quality Appraisal, cada evaluación completa deja estas tres señales:", 0.7, 1.7, 11.9, 0.5, { fontSize: 20 });
  [["ID del trabajo", "Aparece al iniciar la evaluación."], ["Avance", "Escriba «estado» para consultarlo."], ["Enlace al Excel", "Descárguelo en cuanto aparezca: es temporal."]].forEach(([h, t], i) => {
    const x = 0.7 + i * 4.15; card(s, x, 2.55, 3.6, 2.05); num(s, i + 1, x + 0.3, 2.8, 0.6, C.accent1);
    txt(s, h, x + 1.1, 2.8, 2.4, 0.6, { fontSize: 22, bold: true, color: C.text2, valign: "middle" }); txt(s, t, x + 0.3, 3.6, 3.1, 0.8); if (i < 2) arrow(s, x + 3.68, 3.42); });
  card(s, 0.7, 5.05, 11.9, 0.95, C.accent4);
  txt(s, [b("Si recibe una valoración sin ID del trabajo ni Excel, no la use. "), { text: "Avise a quien le envió el plugin." }], 1.05, 5.05, 11.2, 0.95, { fontSize: 20, color: C.background1, valign: "middle" });
  txt(s, "Los resultados son asistidos por IA y requieren validación experta.", 0.7, 6.3, 11.0, 0.4); }

{ const s = slide("Su copia no se actualiza sola", "OpenAI Help Center: la copia importada no recibe actualizaciones del creador. Repetir la importación se deduce de ahí; OpenAI no detalla ese paso.");
  [["Hay una versión nueva", "Recibirá otro archivo ZIP."], ["Repita los pasos 1 a 4", "Use siempre el ZIP más reciente."], ["Pruebe otra vez", "Si ve dos copias, elija la nueva."]].forEach(([h, t], i) => {
    const y = 1.9 + i * 1.5; num(s, i + 1, 0.7, y + 0.05, 0.85); txt(s, h, 1.95, y, 5.4, 0.5, { fontSize: 24, bold: true, color: C.text2 }); txt(s, t, 1.95, y + 0.55, 5.4, 0.5); });
  card(s, 7.9, 1.9, 4.7, 3.9, C.accent1); txt(s, "No reenvíe su copia", 8.3, 2.3, 3.9, 0.5, { fontSize: 24, bold: true, color: C.background1 });
  txt(s, "Si un colega necesita el asistente, que lo pida a la persona que lo distribuye. Así todos reciben la versión vigente.", 8.3, 3.05, 3.9, 2.4, { fontSize: 20, color: C.background1 }); }

{ const s = slide("Si algo no funciona, empiece por aquí");
  const H = t => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent1 } } });
  const rows = [[H("Qué ve"), H("Qué hacer")],
    ["No aparece Plugins o Add ZIP file", "Entre a chatgpt.com desde un computador. Si la cuenta es de su organización, pida el permiso Upload plugins."],
    ["Tiene una carpeta en vez de un ZIP", "Descargue de nuevo el archivo con otro navegador y no lo descomprima."],
    ["ChatGPT responde sin usar el asistente", "Abra un chat nuevo y elija el plugin con + o con @ antes de escribir."],
    ["Recibe una valoración sin ID del trabajo ni Excel", "No la use. Avise a la persona que le envió el plugin."],
    ["Aparece otro error", "Envíe una captura de pantalla completa a la persona que le envió el plugin."]];
  s.addTable(rows.map((r, i) => i ? [{ text: r[0], options: { bold: true, color: C.text2 } }, { text: r[1], options: { color: C.text1 } }] : r),
    { x: 0.7, y: 1.7, w: 11.9, colW: [4.4, 7.5], rowH: [0.5, 0.85, 0.75, 0.75, 0.75, 0.75], fontSize: 18, valign: "middle", margin: [0.05, 0.15, 0.05, 0.15], border: { type: "solid", pt: 1, color: "D5E0DE" } }); }

(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log(OUT); })();
