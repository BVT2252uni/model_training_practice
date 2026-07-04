import json
import os
import re
import tempfile
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import pytesseract
pytesseract.pytesseract.tesseract_cmd = "C:/Program Files/Tesseract-OCR/tesseract.exe"
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

## Настройка устройства
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

## Логи
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)

## Загрузка модели
MODEL_NAME = "Tanishq71/sroie-layoutlmv3"
processor = LayoutLMv3Processor.from_pretrained(MODEL_NAME, apply_ocr=False)
model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_NAME).to(device)
model.eval()

FIELD_COLORS = {
    "COMPANY": (0, 255, 0),
    "DATE": (255, 0, 0),
    "ADDRESS": (0, 0, 255),
    "TOTAL": (255, 255, 0),
}
DEFAULT_COLOR = (128, 128, 128)


## Вспомогательные функции
def get_ocr_tesseract(image: Image.Image) -> Tuple[List[str], List[List[int]]]:
    """Извлекает слова и bbox из изображения."""
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    words, boxes = [], []
    for i in range(len(data['text'])):
        if int(data['conf'][i]) > 0 and data['text'][i].strip():
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            words.append(data['text'][i])
            boxes.append([x, y, x + w, y + h])
    return words, boxes


def normalize_boxes(boxes, width, height):
    norm = []
    for (x1, y1, x2, y2) in boxes:
        nx1 = int(max(0, min(1000, x1 * 1000 / width)))
        ny1 = int(max(0, min(1000, y1 * 1000 / height)))
        nx2 = int(max(0, min(1000, x2 * 1000 / width)))
        ny2 = int(max(0, min(1000, y2 * 1000 / height)))
        norm.append([nx1, ny1, nx2, ny2])
    return norm


def parse_ner_output(tokens, predictions, probabilities, label_map):
    field_texts = {}
    field_probs = {}
    current_label = None
    current_entity_tokens = []
    current_probs = []

    for idx, (token, pred, prob_vec) in enumerate(zip(tokens, predictions, probabilities)):
        label = label_map[pred]
        confidence = float(prob_vec[pred])

        if token in ["[CLS]", "[SEP]", "[PAD]"]:
            continue

        if label == "O":
            if current_label is not None and current_entity_tokens:
                raw = "".join(current_entity_tokens)
                cleaned = raw.replace("Ġ", " ").strip()
                cleaned = re.sub(r'\s+', ' ', cleaned)
                if cleaned:
                    field_texts.setdefault(current_label, []).append(cleaned)
                    avg_prob = sum(current_probs) / len(current_probs) if current_probs else 0.0
                    field_probs[current_label] = field_probs.get(current_label, 0.0) + avg_prob
                current_label = None
                current_entity_tokens = []
                current_probs = []
            continue

        if label.startswith("B-"):
            if current_label is not None and current_entity_tokens:
                raw = "".join(current_entity_tokens)
                cleaned = raw.replace("Ġ", " ").strip()
                cleaned = re.sub(r'\s+', ' ', cleaned)
                if cleaned:
                    field_texts.setdefault(current_label, []).append(cleaned)
                    avg_prob = sum(current_probs) / len(current_probs) if current_probs else 0.0
                    field_probs[current_label] = field_probs.get(current_label, 0.0) + avg_prob
            current_label = label[2:]
            current_entity_tokens = [token]
            current_probs = [confidence]
        elif label.startswith("I-") and current_label == label[2:]:
            current_entity_tokens.append(token)
            current_probs.append(confidence)
        else:
            if current_label is not None and current_entity_tokens:
                raw = "".join(current_entity_tokens)
                cleaned = raw.replace("Ġ", " ").strip()
                cleaned = re.sub(r'\s+', ' ', cleaned)
                if cleaned:
                    field_texts.setdefault(current_label, []).append(cleaned)
                    avg_prob = sum(current_probs) / len(current_probs) if current_probs else 0.0
                    field_probs[current_label] = field_probs.get(current_label, 0.0) + avg_prob
            current_label = None
            current_entity_tokens = []
            current_probs = []

    if current_label is not None and current_entity_tokens:
        raw = "".join(current_entity_tokens)
        cleaned = raw.replace("Ġ", " ").strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        if cleaned:
            field_texts.setdefault(current_label, []).append(cleaned)
            avg_prob = sum(current_probs) / len(current_probs) if current_probs else 0.0
            field_probs[current_label] = field_probs.get(current_label, 0.0) + avg_prob

    for field in field_probs:
        count = len(field_texts.get(field, []))
        if count > 0:
            field_probs[field] = field_probs[field] / count
        else:
            field_probs[field] = 0.0

    result_fields = {k: " ".join(v) for k, v in field_texts.items()}
    return result_fields, field_probs


def predict_and_visualize(image: Image.Image):
    ## 1. OCR
    words, boxes = get_ocr_tesseract(image)
    if not words:
        return image, {"error": "No text found"}, 0.0, {"error": "No text"}, "{}", {}

    width, height = image.size
    norm_boxes = normalize_boxes(boxes, width, height)

    ## 2. Инференс
    encoding = processor(
        image,
        words,
        boxes=norm_boxes,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model(**encoding)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]  # (seq_len, num_labels)
    preds = logits.argmax(-1).squeeze().cpu().tolist()
    label_map = model.config.id2label

    tokens = processor.tokenizer.convert_ids_to_tokens(encoding.input_ids[0].cpu().tolist())

    ## 3. Группировка полей и уверенность
    field_texts, field_probs = parse_ner_output(tokens, preds, probs, label_map)

    ## 4. Подготовка JSON
    output_json = {}
    for field in ["COMPANY", "DATE", "ADDRESS", "TOTAL"]:
        output_json[field] = field_texts.get(field, "")

    ## 5. Визуализация: рисуем bbox для токенов, которые относятся к полям
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()

    for field, text in field_texts.items():
        if not text:
            continue
        color = FIELD_COLORS.get(field, DEFAULT_COLOR)
        field_words = text.split()
        for i, word in enumerate(words):
            if word in field_words:
                x1, y1, x2, y2 = boxes[i]
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                draw.text((x1, y1-15), word, fill=color, font=font)

    ## 6. Сбор статистики
    total_fields = len(field_texts)
    probs_list = list(field_probs.values())
    avg_confidence = sum(probs_list) / len(probs_list) if probs_list else 0.0
    avg_confidence = float(avg_confidence)

    stats = {
        "total_fields_found": total_fields,
        "average_confidence": avg_confidence,
        "fields": field_probs
    }

    ## 7. JSON-строка для вывода
    json_str = json.dumps(output_json, indent=2, ensure_ascii=False)

    return image, output_json, avg_confidence, stats, json_str


## PDF-отчёт
def create_pdf_report(image: Image.Image, output_json: Dict, avg_conf: float,
                      stats: Dict, timestamp: str, save_path: str):
    """
    Создаёт PDF-отчёт с изображением и таблицей полей.
    Использует системные шрифты с поддержкой кириллицы.
    Изображение масштабируется с ограничением по ширине и высоте, чтобы поместиться на странице.
    """
    ## шрифты с поддержкой кирилицы для разных платформ
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/times.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttf",
        "/System/Library/Fonts/STHeiti Light.ttc",
    ]
    font_name = None
    for path in font_paths:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont('CustomFont', path))
                font_name = 'CustomFont'
                print(f"[PDF] Используется шрифт: {path}")
                break
            except:
                continue
    if font_name is None:
        print("[PDF] Шрифт с поддержкой кириллицы не найден, используется стандартный (возможны проблемы с отображением).")
        font_name = 'Helvetica'

    doc = SimpleDocTemplate(save_path, pagesize=A4,
                            rightMargin=72, leftMargin=72,
                            topMargin=72, bottomMargin=72)

    styles = getSampleStyleSheet()
    style_heading = ParagraphStyle(
        'Heading1', parent=styles['Heading1'],
        fontName=font_name,
        fontSize=16, alignment=TA_CENTER, spaceAfter=12
    )
    style_normal = ParagraphStyle(
        'Normal', parent=styles['Normal'],
        fontName=font_name,
        fontSize=11, alignment=TA_LEFT, spaceAfter=6
    )
    style_centered = ParagraphStyle(
        'Centered', parent=styles['Normal'],
        fontName=font_name,
        fontSize=11, alignment=TA_CENTER, spaceAfter=6
    )

    elements = []

    ## Заголовок
    elements.append(Paragraph("Отчёт по извлечению полей из чека", style_heading))
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph(f"Дата обработки: {timestamp}", style_normal))
    elements.append(Spacer(1, 0.2*inch))

    ## маштабирование картинки
    max_img_width = 450
    max_img_height = 550
    w, h = image.size
    scale = min(max_img_width / w, max_img_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    if new_w > max_img_width:
        new_w = max_img_width
        new_h = int(h * (max_img_width / w))
    if new_h > max_img_height:
        new_h = max_img_height
        new_w = int(w * (max_img_height / h))
    if new_w < 100 or new_h < 100:
        new_w = max(100, new_w)
        new_h = max(100, new_h)

    img_path = os.path.join(LOGS_DIR, f"temp_{timestamp}.png")
    image.save(img_path, "PNG")
    rl_img = RLImage(img_path, width=new_w, height=new_h)
    elements.append(rl_img)
    elements.append(Spacer(1, 0.2*inch))

    ## Таблица полей
    data = [["Поле", "Значение", "Уверенность"]]
    for field in ["COMPANY", "DATE", "ADDRESS", "TOTAL"]:
        value = output_json.get(field, "")
        conf = stats.get("fields", {}).get(field, 0.0)
        data.append([field, value, f"{conf:.4f}"])

    table = Table(data, colWidths=[80, 250, 80])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), font_name),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 0.2*inch))

    ## Статистика
    elements.append(Paragraph(f"Общее количество найденных полей: {stats.get('total_fields_found', 0)}", style_normal))
    elements.append(Paragraph(f"Средняя уверенность модели: {avg_conf:.4f}", style_normal))

    ## Подпись
    elements.append(Spacer(1, 0.5*inch))
    elements.append(Paragraph("Отчёт сгенерирован автоматически.", style_centered))

    doc.build(elements)

    ## Удаляем временный файл изображения
    if os.path.exists(img_path):
        os.remove(img_path)


## Gradio интерфейс
def process_image(image):
    pil_image = Image.fromarray(image).convert("RGB")
    vis_image, output_json, avg_conf, stats, json_str = predict_and_visualize(pil_image)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"receipt_{timestamp}.json"
    log_path = os.path.join(LOGS_DIR, log_filename)

    log_data = {
        "timestamp": timestamp,
        "extracted_fields": output_json,
        "statistics": stats,
        "average_confidence": avg_conf
    }

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"[LOG] Статистика сохранена в {log_path}")

    ## Сохраняем JSON во временный файл для скачивания
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)
        json_path = f.name

    ## Генерация PDF-отчёта
    pdf_filename = f"receipt_report_{timestamp}.pdf"
    pdf_path = os.path.join(LOGS_DIR, pdf_filename)
    create_pdf_report(vis_image, output_json, avg_conf, stats, timestamp, pdf_path)
    print(f"[PDF] Отчёт сохранён в {pdf_path}")

    return (vis_image, output_json, avg_conf, json_str, json_path, stats, pdf_path)


## Создаём интерфейс Gradio
with gr.Blocks(title="LayoutLMv3 - Извлечение полей из чека") as demo:
    gr.Markdown("""
    #Извлечение полей из чека с помощью LayoutLMv3
    Загрузите изображение чека, и модель выделит поля: **COMPANY**, **DATE**, **ADDRESS**, **TOTAL**.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Загрузите изображение чека", type="numpy")
            submit_btn = gr.Button("Анализировать", variant="primary")
        with gr.Column(scale=1):
            output_image = gr.Image(label="Результат с выделенными полями", type="pil")

    with gr.Row():
        with gr.Column(scale=1):
            json_output = gr.JSON(label="Извлечённые данные (JSON)")
            confidence_output = gr.Number(label="Средняя уверенность модели", precision=4)
        with gr.Column(scale=1):
            json_text = gr.Textbox(label="JSON (текст)", lines=10)
            download_json = gr.File(label="Скачать JSON")

    with gr.Row():
        stats_output = gr.JSON(label="Статистика")

    with gr.Row():
        download_pdf = gr.File(label="Скачать PDF-отчёт")

    with gr.Row():
        log_status = gr.Markdown("**Логи сохраняются в папку `logs/`**")

    ## Обработка
    submit_btn.click(
        fn=process_image,
        inputs=input_image,
        outputs=[output_image, json_output, confidence_output, json_text,
                 download_json, stats_output, download_pdf]
    )

    gr.Markdown("""
    ---
    **Как это работает:**
    1. Tesseract извлекает текст и координаты слов.
    2. LayoutLMv3 классифицирует каждый токен на метки: COMPANY, DATE, ADDRESS, TOTAL.
    3. Токены группируются в поля, вычисляется средняя уверенность.
    4. На изображении рисуются рамки цветом, соответствующим полю.
    5. Автоматически создаётся PDF-отчёт с изображением и таблицей полей.
    """)

if __name__ == "__main__":
    demo.launch(share=False)