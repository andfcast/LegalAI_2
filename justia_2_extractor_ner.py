import spacy
from spacy.pipeline import EntityRuler
from spacy import displacy

# Se carga el modelo 
# Usamos el modelo mediano en español que incluye vectores de palabras
nlp = spacy.load("es_core_news_md")

# Creamos el componente EntityRuler antes de otros componentes para asegurar 
# que nuestras reglas institucionales tengan prioridad sobre el modelo estadístico base
ruler = nlp.add_pipe("entity_ruler", before="ner")

# 2. DEFINICIÓN DE PATRONES PERSONALIZADOS CON ENTITYRULER
# Diseñamos patrones lingüísticos usando expresiones y tokens para capturar 
# la estructura exacta de las normas colombianas y los tipos de violencia.
patrones = [
    # --- Categoría: NORMAS JURÍDICAS (NORMA) ---
    {
        "label": "NORMA", 
        "pattern": [
            {"LOWER": {"IN": ["ley", "decreto", "código", "sentencia"]}}, 
            {"SHAPE": "dXd", "OP": "?"}, # Captura números de leyes complejas (ej. 100 o C-591)
            {"IS_DIGIT": True, "OP": "?"}, 
            {"LOWER": "de", "OP": "?"}, 
            {"IS_DIGIT": True, "OP": "?"} # Captura el año (ej. 1993)
        ]
    },
    {
        "label": "NORMA", 
        "pattern": [{"LOWER": "constitución"}, {"LOWER": "política"}]
    },
    
    # --- Categoría: TIPOS DE VIOLENCIA (VIOLENCIA) ---
    {
        "label": "VIOLENCIA", 
        "pattern": [{"LOWER": "violencia"}, {"LOWER": "intrafamiliar"}]
    },
    {
        "label": "VIOLENCIA", 
        "pattern": [{"LOWER": "violencia"}, {"LOWER": "económica"}]
    },
    {
        "label": "VIOLENCIA", 
        "pattern": [{"LOWER": "violencia"}, {"LOWER": "patrimonial"}]
    },
    {
        "label": "VIOLENCIA", 
        "pattern": [{"LOWER": "violencia"}, {"LOWER": "de"}, {"LOWER": "género"}]
    },
    {
        "label": "VIOLENCIA", 
        "pattern": [{"LOWER": "violencia"}, {"LOWER": "psicológica"}]
    }
]

# Añadimos los patrones al pipeline
ruler.add_patterns(patrones)

# 3. RECOPILACIÓN / SIMULACIÓN DE 10 TEXTOS DE SENTENCIAS BREVES COLOMBIANAS
sentencias_breves = [
    "Sentencia 01: El ciudadano Juan Pérez interpuso una demanda de alimentos el 15 de marzo de 2024 invocando la Ley 100 de 1993.",
    "Sentencia 02: Se resuelve sancionar al imputado por incurrir en conductas constitutivas de violencia intrafamiliar reiterada contra su cónyuge.",
    "Sentencia 03: La Comisaría de Familia dictó medidas de protección a favor de María Gómez para detener la violencia económica ejercida en el hogar.",
    "Sentencia 04: Este juzgado civil determina que el contrato privado vulnera lo dispuesto en el Código de Comercio y la Constitución Política.",
    "Sentencia 05: El 22 de enero de 2023, Carlos Rodríguez fue vinculado al proceso penal por el delito de hurto calificado agravado.",
    "Sentencia 06: La accionante alega que la retención de sus documentos personales configura un claro escenario de violencia patrimonial.",
    "Sentencia 07: Con base en la Sentencia C-591 de 2005, la Corte Constitucional amparó los derechos fundamentales del procesado de manera inmediata.",
    "Sentencia 08: La doctora Ana Martínez resolvió el litigio laboral aplicando de manera preferente los principios del Código Sustantivo del Trabajo.",
    "Sentencia 09: Se remite el expediente a la Fiscalía General de la Nación debido a indicios claros de violencia psicológica y agresiones físicas.",
    "Sentencia 10: El dictamen final emitido el 05 de junio de 2025 por el juez penal determinó la culpabilidad del procesado Luis Narváez."
]

# 4. PERSONALIZACIÓN VISUAL PARA DISPLACY
# Definimos colores específicos para cada entidad con el fin de facilitar la auditoría visual
colors = {
    "NORMA": "#ff9ff3",       # Rosa claro para leyes y códigos
    "VIOLENCIA": "#ff6b6b",   # Rojo para tipos de violencia (crítico)
    "PER": "#54a0ff",         # Azul para nombres de personas (nativo de spaCy)
    "MISC": "#1dd1a1",        # Verde para entidades misceláneas
    "LOC": "#feca57"          # Amarillo para locaciones/jurisdicciones
}
options = {"ents": ["NORMA", "VIOLENCIA", "PER", "DATE", "LOC"], "colors": colors}

# 5. PROCESAMIENTO Y EXTRACCIÓN DE ENTIDADES
print("=== EXTRACTOR NER SOBRE EXPEDIENTES DE JUSTIA EN EJECUCIÓN===\n")

for i, texto in enumerate(sentencias_breves, 1):
    doc = nlp(texto)
    
    print(f"--- ANÁLISIS DE TEXTO JURÍDICO #{i} ---")
    print(f"Texto original: {texto}\n")
    print("Entidades Detectadas:")
    
    # Iteramos sobre las entidades encontradas por el modelo híbrido
    for ent in doc.ents:
        # Mapeo amigable de etiquetas nativas y personalizadas
        tipo_entidad = ent.label_
        if tipo_entidad == "PER": tipo_entidad = "PERSONA"
        if tipo_entidad == "DATE": tipo_entidad = "FECHA"
        
        print(f"  • [{tipo_entidad}]: '{ent.text}' (Posición: {ent.start_char}-{ent.end_char})")
    print("\n" + "="*80 + "\n")