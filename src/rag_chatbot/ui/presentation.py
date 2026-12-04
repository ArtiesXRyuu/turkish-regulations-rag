"""Gradio Blocks for the local Turkish research interface."""

import logging
from time import perf_counter

from .rendering import MODES, STATUSES, cards, health_panel
from .security import validate_question

TITLE = "Üniversite Mevzuat Asistanı"
EXAMPLES = (
    "Kayıt yenilemede hangi belge verilir?",
    "Kaçırılan sınavın yerine yapılan oturum haftanın hangi gününde?",
    "Geçiş aşamasında müracaat kaç gün açık?",
    "Geçiş aşamasında müracaat kaç gün açık ve teslim alındısı haftanın hangi günü düzenlenir?",
    "Kurgusal burs başvurusu için hangi belge gerekir?",
)
CSS = """
.gradio-container {max-width: 1256px !important; margin: 0 auto !important;
  padding: clamp(12px, 3.3vw, 45px) !important;}
#rag-header {background: #173d36; border-radius: 22px; padding: clamp(22px, 4vw, 44px);
  color: #f8fcfa; margin-bottom: 14px;}
#rag-header h1 {margin: 8px 0 9px; color: #fff; font-weight: 720;
  letter-spacing: -.037em; font-size: clamp(1.8rem, 4.2vw, 3.05rem); line-height: 1.08;}
#rag-header p {margin: 0; color: #d9ece4; max-width: 70ch;}
.rag-mode {display: inline-flex; background: #e8efec; color: #173d36;
  padding: 5px 11px; font-size: 0.86rem; font-weight: 650; border-radius: 999px;}
#rag-warning {padding: 12px 16px; background: #e8efec; border: 1px solid #cbded5;
  border-radius: 12px; color: #173d36; margin-bottom: 14px;}
#rag-layout {gap: 20px; align-items: flex-start;}
#rag-interaction, #rag-system {min-width: min(100%, 295px) !important;}
#rag-question textarea, #rag-answer textarea {line-height: 1.6; resize: vertical;}
#rag-answer textarea {min-height: 145px; opacity: 1;}
#rag-status input, #rag-status textarea {font-weight: 650; color: #173d36;}
#rag-send {background: #245c48; color: white; border-color: #245c48;}
#rag-send:hover {background: #173d36;}
#rag-sources > div:empty {display: none;}
.rag-source {padding: 15px 17px; background: #fff; border: 1px solid #d8e3de;
  border-radius: 12px; margin: 0 0 10px; color: #202b29; overflow-wrap: anywhere;}
.rag-source h3 {margin: 0 0 12px; font-size: 1rem; color: #173d36;}
.rag-source h3 span {margin-right: 5px;}
.rag-source blockquote {border-left: 3px solid #759d8c; padding: 8px 12px; margin: 13px 0 0;
  background: #eef4f1; white-space: pre-wrap;}
.rag-health {padding: 4px 4px 10px; overflow-wrap: anywhere;}
.rag-health h2 {font-size: 1rem; color: #173d36; margin: 0 0 10px;}
.rag-health dl, .rag-source dl {margin: 0; display: grid; gap: 6px;}
.rag-health dl > div, .rag-source dl > div {display: grid; grid-template-columns: 42% 1fr; gap: 8px;
  border-bottom: 1px solid #e4ebe7; padding-bottom: 6px;}
.rag-health dt, .rag-source dt {font-weight: 640; color: #415851;}
.rag-health dd, .rag-source dd {margin: 0;}
@media(max-width: 650px) {
  #rag-layout {flex-direction: column;}
  #rag-interaction, #rag-system {width: 100%;}
  #rag-header {border-radius: 15px;}
}
"""
_LOG = logging.getLogger("rag_chatbot.ui")


def build_ui(service, settings, allow_undated):
    import gradio as gr

    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.HTML(
            f'<header id="rag-header"><span class="rag-mode">{MODES[service.mode]}</span>'
            f"<h1>{TITLE}</h1><p>Araştırma prototipi · Kaynağa dayalı Türkçe soru-cevap</p></header>"
        )
        gr.HTML('<aside id="rag-warning" aria-label="Korpus uyarısı">'
                "<strong>Sentetik test korpusu kullanılmaktadır.</strong> "
                "Bu araştırma uygulaması resmî üniversite hizmeti değildir. "
                "Yanıtlar gerçek üniversite mevzuatı olarak değerlendirilmemelidir.</aside>")
        with gr.Row(elem_id="rag-layout"):
            with gr.Column(scale=3, elem_id="rag-interaction"):
                question = gr.Textbox(label="Sorunuzu yazın", lines=3, max_lines=6,
                                      placeholder="Örnek: Kayıt yenilemede hangi belge verilir?",
                                      info="Shift + Enter ile de gönderebilirsiniz.",
                                      max_length=settings.question_chars, elem_id="rag-question")
                with gr.Row():
                    submit = gr.Button("Soru sor", variant="primary", elem_id="rag-send")
                    clear = gr.Button("Temizle", variant="secondary", elem_id="rag-clear")
                status = gr.Textbox(label="Yanıt durumu", value="Soru bekleniyor", interactive=False,
                                    elem_id="rag-status")
                answer = gr.Textbox(label="Yanıt", placeholder="Doğrulanmış yanıt burada gösterilir.",
                                    lines=5, max_lines=14, interactive=False, elem_id="rag-answer")
                gr.Markdown("## Kaynaklar")
                sources = gr.HTML(elem_id="rag-sources")
            with gr.Column(scale=2, elem_id="rag-system"):
                with gr.Accordion("Sistem durumu", open=True):
                    health = gr.HTML(health_panel(service, allow_undated))
                examples = gr.Dropdown(EXAMPLES, label="Kurgusal örnek sorular", value=None,
                                       info="Bir örnek seçerek soru alanına aktarın.", elem_id="rag-examples")

        def ask(question_text):
            start = perf_counter()
            metrics = {}
            try:
                bounded = validate_question(question_text, settings.question_chars)
            except ValueError as error:
                yield STATUSES["INVALID_INPUT"], str(error), "", health_panel(service, allow_undated), gr.update(), gr.update()
                return
            yield "Yanıt hazırlanıyor", "", "", health_panel(service, allow_undated), gr.update(interactive=False), gr.update(interactive=False)
            try:
                output = service.answer(bounded)
                code = output["status"]
                citations = cards(output, service.index)
                text = output["answer"]
                metrics = output.get("diagnostics", {})
                if output.get("reason") == "WORKER_ISOLATION_UNAVAILABLE":
                    text = "Model işçisi için istenen Linux ağ yalıtımı başlatılamadı."
                if output.get("reason") == "GENERATION_WORKER_STOPPED":
                    text = "Yerel model durdu. Uygulamayı yeniden başlatın."
            except Exception:
                code, citations, text = "INTERNAL_ERROR", "", "İşlem tamamlanamadı. Uygulama durumunu kontrol edin."
            _LOG.info(
                "request status=%s total_ms=%.1f retrieval_ms=%.1f generation_ms=%.1f "
                "citation_ms=%.2f verification_ms=%.2f worker_rss_mib=%.1f",
                code, (perf_counter() - start) * 1000, metrics.get("retrieval_ms", 0),
                metrics.get("generation_ms", 0), metrics.get("citation_ms", 0),
                metrics.get("claim_verification_ms", 0), metrics.get("peak_rss_mib", 0),
            )
            yield STATUSES.get(code, STATUSES["INTERNAL_ERROR"]), text, citations, health_panel(
                service, allow_undated), gr.update(interactive=True), gr.update(interactive=True)

        prepare = gr.on(
            triggers=[submit.click, question.submit], fn=None, inputs=question, outputs=[status, answer, sources],
            js="""(question) => (question ?? "").trim()
                ? ["Yanıt hazırlanıyor", "", ""]
                : ["Soru geçersiz", "Lütfen bir soru yazın.", ""]""",
            queue=False, trigger_mode="once", api_visibility="private",
        )
        event = prepare.then(fn=ask, inputs=question, outputs=[status, answer, sources, health, submit, clear],
                             trigger_mode="once", concurrency_limit=1, concurrency_id="answer",
                             api_visibility="private", show_progress="minimal")
        clear.click(fn=None, outputs=[question, status, answer, sources, examples],
                    js='() => ["", "Soru bekleniyor", "", "", null]', queue=False, api_visibility="private")
        examples.input(fn=None, inputs=examples, outputs=question, js="(example) => example || ''",
                       queue=False, api_visibility="private")
    demo.queue(max_size=settings.waiting_requests, default_concurrency_limit=settings.concurrency, api_open=False)
    return demo, event["id"]
