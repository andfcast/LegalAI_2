import os
import time
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)

# 1. CONFIGURACIÓN DE REPRODUCIBILIDAD
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# 2. SIMULACIÓN DEL CONJUNTO DE DATOS (200 fragmentos jurídicos colombianos)
# Mapeo de etiquetas: 0: Penal, 1: Civil, 2: Laboral, 3: Familia
categorias = {0: "Penal", 1: "Civil", 2: "Laboral", 3: "Familia"}

plantillas_juridicas = {
    0: [
        "Se solicita la preclusión de la investigación penal por cuanto la conducta desplegada no constituye delito de hurto calificado.",
        "Este despacho judicial dicta medida de aseguramiento en establecimiento carcelario por el delito de homicidio agravado en concurso heterogéneo.",
        "La Fiscalía General de la Nación presentó escrito de acusación contra el sindicado por el delito de tráfico de estupefacientes.",
        "Se interpone recurso de apelación contra la sentencia condenatoria alegando violación al debido proceso y presunción de inocencia."
    ],
    1: [
        "Demanda de declaración de pertenencia por prescripción extraordinaria adquisitiva de dominio sobre el bien inmueble objeto de litigio.",
        "Proceso ejecutivo singular para el cobro de una letra de cambio cuyo plazo de exigibilidad se encuentra plenamente vencido.",
        "Se solicita la resolución del contrato de compraventa por incumplimiento en el pago de las arras estipuladas en la cláusula quinta.",
        "Presentación de acción de responsabilidad civil extracontractual por los daños y perjuicios ocasionados en el accidente de tránsito."
    ],
    2: [
        "Demanda ordinaria laboral para el reconocimiento y pago de prestaciones sociales, cesantías e intereses sancionatorios por despido injusto.",
        "El trabajador solicita el reintegro a su puesto de trabajo invocando el retén social por fuero sindical vigente al momento del despido.",
        "Reclamación administrativa previa para el pago de horas extras, recargos nocturnos y dominicales no reconocidos por el empleador.",
        "Se debate la existencia de un contrato de trabajo realidad tras la simulación mediante contratos de prestación de servicios continuados."
    ],
    3: [
        "Proceso verbal sumario de fijación de cuota alimentaria, custodia y régimen de visitas a favor del menor de edad afectado.",
        "Se solicita la cesación de efectos civiles de matrimonio católico y la consecuente liquidación de la sociedad conyugal por mutuo acuerdo.",
        "Demanda de impugnación de la paternidad legítima fundamentada en la prueba de marcadores genéticos de ADN con exclusión del 100%.",
        "Medida de protección urgente ante el comisario de familia por violencia intrafamiliar y violencia económica reiterada contra la cónyuge."
    ]
}

# Generación sintética hasta completar al menos 200 registros para garantizar volumen mínimo
textos = []
labels = []

for _ in range(50):  # 50 iteraciones * 4 categorías = 200 registros balanceados
    for id_label, frases in plantillas_juridicas.items():
        frase_base = random.choice(frases)
        # Añadir ligeras variaciones para simular lenguaje libre de los usuarios
        variaciones = [
            f"Con urgencia: {frase_base.lower()}",
            f"El usuario manifiesta que presenta un caso de: {frase_base}",
            f"Revisión de expediente prioritario. Detalle: {frase_base}"
        ]
        textos.append(random.choice(variaciones))
        labels.append(id_label)

# 3. DIVISIÓN DEL DATASET (80% Entrenamiento, 20% Evaluación)
textos_ent, textos_eval, labels_ent, labels_eval = train_test_split(
    textos, labels, test_size=0.2, random_state=42, stratify=labels
)

# 4. PREPROCESAMIENTO Y CODIFICACIÓN CON TOKENIZER
# Inicialización del modelo BERT en español recomendado por la consigna
nombre_modelo = "dccuchile/bert-base-spanish-wwm-cased"
tokenizer = BertTokenizer.from_pretrained(nombre_modelo)
modelo = BertForSequenceClassification.from_pretrained(nombre_modelo, num_labels=4)

class JuridicoDataset(Dataset):
    def __init__(self, textos, labels, tokenizer, max_long=128):
        self.encodings = tokenizer(
            textos, 
            truncation=True, 
            padding=False, # Manejado eficientemente por el Data Collator
            max_length=max_long
        )
        self.labels = labels

    def __getitem__(self, id):
        item = {key: torch.tensor(val[id]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[id])
        return item

    def __len__(self):
        return len(self.labels)

dataset_ent = JuridicoDataset(textos_ent, labels_ent, tokenizer)
dataset_eval = JuridicoDataset(textos_eval, labels_eval, tokenizer)

# Se crea función para generar las mét
def generar_metricas_evaluacion(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    return {
        'accuracy': acc,
        'f1': f1
    }

# 7. Con el Trainer de hugging face, se hace el ajuste respectivo
parametros_ent = TrainingArguments(
    output_dir='./resultados_justia',
    num_train_epochs=3,              # Número de pasadas completas sobre los datos
    per_device_train_batch_size=8,   # Tamaño de lote de entrenamiento optimizado
    per_device_eval_batch_size=16,   # Tamaño de lote de evaluación
    warmup_steps=10,                 # Pasos de calentamiento para el optimizador
    weight_decay=0.01,               # Regularización para evitar sobreajuste (overfitting)
    logging_dir='./logs',
    logging_steps=5,
    eval_strategy="epoch",           # Evaluar al final de cada época
    save_strategy="epoch",
    dataloader_pin_memory=False,    
    load_best_model_at_end=True,     # Cargar el mejor modelo basado en métricas
    metric_for_best_model="f1",
    fp16=torch.cuda.is_available(),  # Aceleración por GPU si está disponible
    report_to="none"                 # Desactivar telemetría externa empresarial
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

entrenador = Trainer(
    model=modelo,
    args=parametros_ent,
    train_dataset=dataset_ent,
    eval_dataset=dataset_eval,
    data_collator=data_collator,
    compute_metrics=generar_metricas_evaluacion,
)

# Ejecución del entrenamiento
print("Aplicando entrenamiento de JustIA con BERT (BETO)...")
entrenador.train()
print("Entrenamiento de JustIA con BERT (BETO) finalizado")
time.sleep(2)

# Se ejecuta la evaluación
print("\nEjecutando evaluación...")
resultado_eval = entrenador.evaluate()
print("\nEvaluación finalizada...")
time.sleep(2)

print("\n================ REPORTES DE MÉTRICAS OBTENIDAS ================")
print(f"Precisión Global: {resultado_eval['eval_accuracy']:.4f} ({resultado_eval['eval_accuracy']*100:.2f}%)")
print(f"Métrica F1-Score: {resultado_eval['eval_f1']:.4f} ({resultado_eval['eval_f1']*100:.2f}%)")
print("=================================================================")

# Predicción
print("\n============ SIMULACIÓN EJEMPLO DE PREDICCION JUSTIA ===========")

caso_prueba = (
    "Buenas tardes, mi empleador no me paga las cesantías ni las vacaciones "
    "desde el año pasado y me despidió ayer sin darme ninguna justificación."
)

# Se tokeniza el texto del caso
entradas = tokenizer(
    caso_prueba, 
    return_tensors="pt", 
    truncation=True, 
    max_length=128, 
    padding=True
)

# Se envían los datos de entrada al mismo dispositivo donde está el modelo.
entradas = {k: v.to(modelo.device) for k, v in entradas.items()}

# Se pasa la información por el modelo generado previamente
modelo.eval()
with torch.no_grad():
    salidas = modelo(**entradas)

# Generar las probabilidades a partir del procesamiento de la data obtenida de la aplicación del modelo generado
probabilidades = torch.nn.functional.softmax(salidas.logits, dim=-1).cpu().numpy()[0]
id_clase_obtenida = np.argmax(probabilidades)
nombre_area = categorias[id_clase_obtenida]
precision = probabilidades[id_clase_obtenida] * 100

print("-" * 65)
print(f"Texto del Caso Simulado: '{caso_prueba}'")
print("-" * 65)
print(f"Área del Derecho Asignada por IA: {nombre_area}")
print(f"Porcentaje de Confianza: {precision:.2f}%")
print("-" * 65)
