import json
import torch
import os
import re
import time
from PIL import Image
import pytesseract
pytesseract.pytesseract.tesseract_cmd = "C:/Program Files/Tesseract-OCR/tesseract.exe"
from transformers import (
    LayoutLMv3Processor, LayoutLMv3ForTokenClassification,
    DonutProcessor, VisionEncoderDecoderModel,
    AutoProcessor, AutoModelForImageTextToText,
    Qwen2VLForConditionalGeneration, AutoProcessor,
    AutoTokenizer, AutoModelForTokenClassification
)
import numpy as np
from sklearn.metrics import f1_score

## Настройка устройства
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

## Вспомогательные функции
def get_ocr_tesseract(image_path):
    image = Image.open(image_path).convert("RGB")
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    words, boxes = [], []
    for i in range(len(data['text'])):
        if int(data['conf'][i]) > 0 and data['text'][i].strip():
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            words.append(data['text'][i])
            boxes.append([x, y, x + w, y + h])
    return words, boxes, image.size

def normalize_boxes(boxes, width, height):
    normalized = []
    for (x1, y1, x2, y2) in boxes:
        norm_x1 = int(max(0, min(1000, x1 * 1000 / width)))
        norm_y1 = int(max(0, min(1000, y1 * 1000 / height)))
        norm_x2 = int(max(0, min(1000, x2 * 1000 / width)))
        norm_y2 = int(max(0, min(1000, y2 * 1000 / height)))
        normalized.append([norm_x1, norm_y1, norm_x2, norm_y2])
    return normalized

def parse_ner_output(tokens, predictions, label_map):
    result = {}
    current_label = None
    current_entity = []
    for token, pred in zip(tokens, predictions):
        label = label_map[pred]
        if label == "O":
            if current_label and current_entity:
                raw = "".join(current_entity)
                cleaned = raw.replace("Ġ", " ").strip()
                cleaned = re.sub(r'\s+', ' ', cleaned)
                result.setdefault(current_label, []).append(cleaned)
                current_label = None
                current_entity = []
            continue
        if label.startswith("B-"):
            if current_label and current_entity:
                raw = "".join(current_entity)
                cleaned = raw.replace("Ġ", " ").strip()
                cleaned = re.sub(r'\s+', ' ', cleaned)
                result.setdefault(current_label, []).append(cleaned)
            current_label = label[2:]
            current_entity = [token]
        elif label.startswith("I-") and current_label == label[2:]:
            current_entity.append(token)
        else:
            if current_label and current_entity:
                raw = "".join(current_entity)
                cleaned = raw.replace("Ġ", " ").strip()
                cleaned = re.sub(r'\s+', ' ', cleaned)
                result.setdefault(current_label, []).append(cleaned)
            current_label = None
            current_entity = []
    if current_label and current_entity:
        raw = "".join(current_entity)
        cleaned = raw.replace("Ġ", " ").strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        result.setdefault(current_label, []).append(cleaned)
    for key in result:
        result[key] = " ".join(result[key])
    return result

def load_ground_truth(image_path):
    base = os.path.splitext(image_path)[0]
    json_path = base + ".json"
    if not os.path.exists(json_path):
        return None
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    normalized = {}
    for key in ['company', 'date', 'address', 'total']:
        val = data.get(key, data.get(key.capitalize(), ""))
        normalized[key] = str(val).strip() if val else ""
    return normalized

def normalize_field(s):
    if not s:
        return ""
    s = re.sub(r'[,\s]+', ' ', s).strip()
    return s.lower()

def parse_date_to_yyyymmdd(s):
    if not s:
        return ""
    numbers = re.findall(r'\d+', s)
    if len(numbers) < 3:
        return ""
    nums = [int(n) for n in numbers[:3]]
    if nums[0] >= 1900 and nums[0] <= 2100 and 1 <= nums[1] <= 12 and 1 <= nums[2] <= 31:
        year, month, day = nums
    elif nums[2] >= 1900 and nums[2] <= 2100 and 1 <= nums[0] <= 31 and 1 <= nums[1] <= 12:
        day, month, year = nums
    elif nums[2] >= 1900 and nums[2] <= 2100 and 1 <= nums[1] <= 31 and 1 <= nums[0] <= 12:
        month, day, year = nums
    else:
        return ""
    if day < 1 or day > 31 or month < 1 or month > 12:
        return ""
    return f"{year:04d}{month:02d}{day:02d}"

def normalize_number(s):
    if not s:
        return None
    s_clean = re.sub(r'[,\s]', '', s)
    try:
        return float(s_clean)
    except:
        return None

def extract_fields_with_regex(text):
    """Извлекает поля из текста с помощью регулярных выражений."""
    result = {}
    patterns = {
        "company": r"(?:Company|Shop|Store|Merchant|Outlet)[\s:]+([A-Za-z0-9\s&']+)",
        "date": r"(\d{2}[\/\-\.]\d{2}[\/\-\.]\d{4})",
        "total": r"(?:Total|TOTAL|Amount|AMOUNT)[\s:]+([\d,]+\.\d{2})",
        "address": r"(?:Address|Addr)[\s:]+([A-Za-z0-9\s,\.\-]+)"
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            result[key] = match.group(1).strip()
    return result

def compute_f1(pred_dict, true_dict, debug=False):
    labels = ['company', 'date', 'address', 'total']
    preds = []
    trues = []
    pred_norm = {k.lower(): v for k, v in pred_dict.items()}
    for label in labels:
        pred_val = pred_norm.get(label, "")
        true_val = true_dict.get(label, "")
        match = False
        if label == 'date':
            pred_clean = parse_date_to_yyyymmdd(pred_val)
            true_clean = parse_date_to_yyyymmdd(true_val)
            match = (pred_clean == true_clean and pred_clean != "")
        elif label == 'total':
            pred_num = normalize_number(pred_val)
            true_num = normalize_number(true_val)
            if pred_num is not None and true_num is not None:
                match = abs(pred_num - true_num) < 0.01
        else:
            pred_clean = normalize_field(pred_val)
            true_clean = normalize_field(true_val)
            match = (pred_clean == true_clean and pred_clean != "")
        if debug:
            if label == 'date':
                print(f"    {label}: pred='{pred_clean}' | true='{true_clean}' | match={match}")
            else:
                print(f"    {label}: pred='{pred_val[:50]}' | true='{true_val[:50]}' | match={match}")
        preds.append(1 if match else 0)
        trues.append(1 if true_val != "" else 0)
    if sum(trues) == 0:
        return 0.0
    return f1_score(trues, preds, average='micro')

## 1. LayoutLMv3
def load_layoutlmv3():
    print("Загрузка LayoutLMv3...")
    processor = LayoutLMv3Processor.from_pretrained(
        "Tanishq71/sroie-layoutlmv3", apply_ocr=False
    )
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "Tanishq71/sroie-layoutlmv3"
    ).to(device)
    return processor, model

def predict_layoutlmv3(image_path, model_pair):
    processor, model = model_pair
    image = Image.open(image_path).convert("RGB")
    words, boxes, (width, height) = get_ocr_tesseract(image_path)
    if not words:
        return {"error": "No text found"}
    norm_boxes = normalize_boxes(boxes, width, height)
    encoding = processor(
        image, words, boxes=norm_boxes,
        return_tensors="pt", truncation=True,
        padding="max_length", max_length=512
    ).to(device)
    with torch.no_grad():
        outputs = model(**encoding)
    preds = outputs.logits.argmax(-1).squeeze().cpu().tolist()
    labels = model.config.id2label
    tokens = processor.tokenizer.convert_ids_to_tokens(encoding.input_ids[0])
    return parse_ner_output(tokens, preds, labels)

## 2. Donut
def load_donut():
    print("Загрузка Donut...")
    processor = DonutProcessor.from_pretrained("rhovhannisyan/dmr-invoice-extractor")
    model = VisionEncoderDecoderModel.from_pretrained("rhovhannisyan/dmr-invoice-extractor").to(device)
    return processor, model

def predict_donut(image_path, model_pair):
    processor, model = model_pair
    image = Image.open(image_path).convert("RGB")
    task_prompt = "<s_invoice>"
    inputs = processor(image, task_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs.input_ids,
            pixel_values=inputs.pixel_values,
            max_length=512,
            num_beams=5,
            early_stopping=True
        )
    result_text = processor.decode(outputs[0], skip_special_tokens=True)
    result = {}
    ## Ищем DocumentDate
    date_match = re.search(r'<s_DocumentDate>\s*(.*?)\s*</s_DocumentDate>', result_text)
    if date_match:
        result['date'] = date_match.group(1).strip()
    ## Ищем GrossAmount
    total_match = re.search(r'<s_GrossAmount>\s*(.*?)\s*</s_GrossAmount>', result_text)
    if total_match:
        result['total'] = total_match.group(1).strip()
    ## company и address не извлекаются, оставляем пустыми
    return result

## 3. GOT-OCR
def load_got_ocr():
    print("Загрузка GOT-OCR...")
    processor = AutoProcessor.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf")
    model = AutoModelForImageTextToText.from_pretrained(
        "stepfun-ai/GOT-OCR-2.0-hf",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    ).to(device)
    return processor, model

def predict_got_ocr(image_path, model_pair):
    processor, model = model_pair
    image = Image.open(image_path).convert("RGB")
    try:
        inputs = processor(image, return_tensors="pt").to(device)
        with torch.no_grad():
            generate_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=4096,
                tokenizer=processor.tokenizer,
                stop_strings="<|im_end|>"
            )
        ## Декодируем только сгенерированную часть
        recognized_text = processor.decode(
            generate_ids[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        extracted = extract_fields_with_regex(recognized_text)
        extracted["raw_text"] = recognized_text
        return extracted
    except Exception as e:
        return {"error": f"GOT-OCR inference error: {str(e)}"}

## 4. Qwen2-VL-2B-Instruct
def load_qwen2_vl():
    print("Загрузка Qwen2-VL-2B-Instruct...")
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype="auto",
        device_map="auto"
    )
    return processor, model

def predict_qwen2_vl(image_path, model_pair):
    processor, model = model_pair
    image = Image.open(image_path).convert("RGB")
    ## Формируем сообщение для Qwen2-VL
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "Extract the company name, date, address, and total amount from this receipt. "
                        "Return ONLY a JSON object with keys 'company', 'date', 'address', 'total'. "
                        "Do not add any extra text or explanation."
                    ),
                },
            ],
        }
    ]
    ## Применяем шаблон чата
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ## Обрабатываем изображения
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)
    generated_ids = generated_ids[:, inputs.input_ids.shape[1]:]
    response = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    ## Парсим JSON
    response = response.strip()
    if response.startswith("```json"):
        response = response[7:]
    if response.endswith("```"):
        response = response[:-3]
    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
            except json.JSONDecodeError:
                result = {}
        else:
            result = {}
    for field in ["company", "date", "address", "total"]:
        if field not in result:
            result[field] = ""
    return result

## 5. DistilBERT-NER
def load_distilbert_ner():
    print("Загрузка DistilBERT-NER...")
    tokenizer = AutoTokenizer.from_pretrained("elastic/distilbert-base-uncased-finetuned-conll03-english")
    model = AutoModelForTokenClassification.from_pretrained("elastic/distilbert-base-uncased-finetuned-conll03-english").to(device)
    return tokenizer, model

def predict_distilbert_ner(image_path, model_pair):
    tokenizer, model = model_pair
    words, _, _ = get_ocr_tesseract(image_path)
    if not words:
        return {"error": "No text found"}
    full_text = " ".join(words)
    inputs = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    preds = outputs.logits.argmax(-1).squeeze().cpu().tolist()
    labels = model.config.id2label
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    result = parse_ner_output(tokens, preds, labels)
    mapping = {
        "ORG": "company",
        "DATE": "date",
        "LOC": "address",
        "MONEY": "total",
        "PER": "company"
    }
    mapped = {}
    for k, v in result.items():
        if k in mapping:
            mapped[mapping[k]] = v
    return mapped

## Функция оценки
def evaluate_model(predict_fn, test_samples, model_size_mb):
    total_time = 0.0
    error_count = 0
    f1_scores = []
    valid_samples = 0
    debug_limit = 3

    for idx, img_path in enumerate(test_samples):
        true_dict = load_ground_truth(img_path)
        if true_dict is None:
            continue
        valid_samples += 1
        debug = (idx < debug_limit)

        start = time.time()
        try:
            pred = predict_fn(img_path)
        except Exception as e:
            print(f"Ошибка при обработке {img_path}: {e}")
            error_count += 1
            pred = {"error": str(e)}
        elapsed = time.time() - start
        total_time += elapsed

        if debug:
            print(f"\n--- Отладка для {os.path.basename(img_path)} ---")
            print("Ground truth:", true_dict)
            print("Prediction  :", pred)

        if isinstance(pred, dict) and "error" not in pred:
            f1 = compute_f1(pred, true_dict, debug=debug)
            f1_scores.append(f1)
        else:
            f1_scores.append(0.0)
        if debug:
            print(f"F1 для этого изображения: {f1:.4f}")

    avg_time = total_time / valid_samples if valid_samples > 0 else 0
    avg_f1 = np.mean(f1_scores) if f1_scores else 0.0

    return {
        "avg_time_sec": avg_time,
        "errors": error_count,
        "size_mb": model_size_mb,
        "avg_f1": avg_f1,
        "samples_processed": valid_samples
    }

## Главная функция
def main():
    test_dir = "test_samples"
    if not os.path.exists(test_dir):
        print(f"Папка {test_dir} не найдена.")
        return

    test_images = []
    for f in os.listdir(test_dir):
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            base = os.path.splitext(f)[0]
            json_path = os.path.join(test_dir, base + ".json")
            if os.path.exists(json_path):
                test_images.append(os.path.join(test_dir, f))

    if not test_images:
        print("Нет изображений с JSON.")
        return

    print(f"Найдено {len(test_images)} пар изображение+JSON.")

    models = [
        {"name": "LayoutLMv3", "load_fn": load_layoutlmv3, "predict_fn": predict_layoutlmv3, "size_mb": 501},
        {"name": "Donut", "load_fn": load_donut, "predict_fn": predict_donut, "size_mb": 810},
        {"name": "GOT-OCR", "load_fn": load_got_ocr, "predict_fn": predict_got_ocr, "size_mb": 1120},
        {"name": "Qwen2-VL", "load_fn": load_qwen2_vl, "predict_fn": predict_qwen2_vl, "size_mb": 4000},
        {"name": "DistilBERT-NER", "load_fn": load_distilbert_ner, "predict_fn": predict_distilbert_ner, "size_mb": 265}
    ]

    results = {}
    for model_info in models:
        print(f"\n=== Модель: {model_info['name']} ===")
        try:
            model_pair = model_info["load_fn"]()
            def make_predict_fn(pair, fn):
                return lambda img: fn(img, pair)
            predict_fn = make_predict_fn(model_pair, model_info["predict_fn"])
            metrics = evaluate_model(predict_fn, test_images, model_info["size_mb"])
            results[model_info["name"]] = metrics
            print(f"  Обработано семплов: {metrics['samples_processed']}")
            print(f"  Среднее время: {metrics['avg_time_sec']:.3f} с")
            print(f"  Ошибок: {metrics['errors']}")
            print(f"  Средний F1: {metrics['avg_f1']:.4f}")
        except Exception as e:
            print(f"  Не удалось загрузить модель: {e}")
            results[model_info["name"]] = {"error": str(e)}

    with open("comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nРезультаты сохранены в comparison_results.json")

if __name__ == "__main__":
    main()