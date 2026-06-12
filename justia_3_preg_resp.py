import os
from haystack import Pipeline, Document
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.builders import PromptBuilder
from haystack.components.generators import HuggingFaceLocalGenerator

# Se construye la base de conocimiento. Se usarán 8 documentos
documentos_fuente = [
    Document(
        content=(
            "La Ley 1010 de 2006 define el acoso laboral como toda conducta persistente y demostrable "
            "ejercida sobre un empleado por un empleador, jefe o compañero, infundiendo miedo, intimidación, "
            "terror y angustia, o induciendo a la renuncia. Las víctimas tienen derecho a denunciar ante el "
            "Comité de Convivencia Laboral o el Ministerio del Trabajo, protección contra el despido (fuero de "
            "retaliación por 6 meses) y sanción económica para el agresor."
        ),
        meta={"fuente": "Ley 1010 de 2006 (Acoso Laboral en Colombia)", "articulo": "Artículo 2 y 7"}
    ),
    Document(
        content=(
            "La Ley 1257 de 2008 dicta normas de sensibilización, prevención y sanción de formas de violencia "
            "y discriminación contra las mujeres. Define la violencia económica como el control o restricción de "
            "ingresos, destrucción de bienes, o el no pago de obligaciones alimentarias. El Estado debe garantizar "
            "asistencia técnica-legal gratuita, subsidios de habitación temporal y medidas de protección inmediatas "
            "a través de las Comisarías de Familia."
        ),
        meta={"fuente": "Ley 1257 de 2008 (No Violencia contra las Mujeres)", "articulo": "Artículo 3 y 12"}
    ),
    Document(
        content=(
            "El Código Sustantivo del Trabajo (CST) en Colombia establece en su artículo 57 las obligaciones "
            "especiales del empleador, entre las cuales destaca guardar absoluto respeto a la dignidad personal del "
            "trabajador, a sus creencias y sentimientos. El incumplimiento grave da derecho al trabajador a terminar "
            "el contrato con justa causa (despido indirecto) y exigir el pago inmediato de indemnizaciones."
        ),
        meta={"fuente": "Código Sustantivo del Trabajo Colombiano", "articulo": "Artículo 57 y 62"}
    ),
    Document(
        content=(
            "La Ley 1480 de 2011 (Estatuto del Consumidor) regula los derechos de los consumidores en Colombia. "
            "Otorga el derecho a recibir productos de calidad, información veraz, protección contra la publicidad "
            "engañosa y el derecho de retracto en compras no presenciales (compras virtuales) dentro de los 5 días "
            "hábiles siguientes a la entrega del producto."
        ),
        meta={"fuente": "Ley 1480 de 2011 (Estatuto del Consumidor)", "articulo": "Artículo 5 y 47"}
    ),
    Document(
        content=(
            "La Ley 820 de 2003 rige el arrendamiento de vivienda urbana en Colombia. Determina que el arrendador "
            "puede dar por terminado el contrato de forma unilateral ante el no pago de los servicios públicos "
            "que causen la desconexión del servicio, o por el subarriendo total o parcial del inmueble sin "
            "autorización expresa. Por su parte, el inquilino tiene derecho a servicios públicos continuos "
            "y a exigir la devolución del depósito si se pactaron garantías ilegales."
        ),
        meta={"fuente": "Ley 820 de 2003 (Arrendamiento de Vivienda Urbana)", "articulo": "Artículo 9 y 22"}
    ), 
    Document(
        content=(
            "El Código de la Infancia y la Adolescencia (Ley 1098 de 2006) establece que los niños, niñas y "
            "adolescentes tienen derecho a los alimentos, lo cual comprende todo lo necesario para el sustento, "
            "habitación, vestido, asistencia médica, recreación y educación. La obligación alimentaria recae sobre "
            "ambos padres y su incumplimiento injustificado puede acarrear desde medidas ejecutivas de embargo "
            "de salario hasta el inicio de un proceso penal por el delito de inasistencia alimentaria."
        ),
        meta={"fuente": "Ley 1098 de 2006 (Código de la Infancia y la Adolescencia)", "articulo": "Artículo 24 y 129"}
    )
]

# Inicializamos el almacén de datos seguro en memoria (Gobernanza local)
document_store = InMemoryDocumentStore()
document_store.write_documents(documentos_fuente)

# Se crea un prompt que limita rígidamente a la IA, así se evita que tome textos o invente, sino que se limite a lo que encuentre.
# en los documentos fuentes ques agregaron. 
prompt_limite_ia = """
Eres el Asistente Virtual Legal 'JustIA', un sistema de apoyo preliminar ético para el Consultorio Jurídico.
Tu labor es responder la pregunta del usuario basándote ÚNICAMENTE en los fragmentos legales adjuntos. 

Si la respuesta no se encuentra explícitamente en los documentos, di de forma honesta: 'Información no encontrada en la base de datos local. Por favor consulte directamente a un docente del consultorio.'

Fragmentos Legales de Contexto:
{% for doc in documents %}
- {{ doc.content }} (Fuente: {{ doc.meta['fuente'] }}, {{ doc.meta['articulo'] }})
{% endfor %}

Pregunta del Ciudadano: {{ query }}

Respuesta Estructurada (Incluye la norma exacta y los pasos a seguir):
"""

# =================================================================
# STEP 3: ENSAMBLAJE DE LA PIPELINE DE RAG (HAYSTACK)
# =================================================================
# 1. Buscador (Retriever): Encuentra los documentos más relevantes
buscador = InMemoryBM25Retriever(document_store=document_store, top_k=2)

# 2. Diseñador del prompt
creador_prompt = PromptBuilder(template=prompt_limite_ia)

# 3. Generador de Respuesta Corta: Usamos un modelo open-source en español
# (Apto para CPUs de computadores estándar o entornos Colab)
generador = HuggingFaceLocalGenerator(
    model="Qwen/Qwen2.5-1.5B-Instruct", # Modelo excelente, libre y con gran soporte en español
    task="text-generation",
    generation_kwargs={"max_new_tokens": 250, "temperature": 0.1}
)

# Creamos y conectamos las piezas del flujo lógico
rag_pipeline = Pipeline()
rag_pipeline.add_component("retriever", buscador)
rag_pipeline.add_component("prompt_builder", creador_prompt)
rag_pipeline.add_component("generator", generador)

rag_pipeline.connect("retriever", "prompt_builder.documents")
rag_pipeline.connect("prompt_builder", "generator")

# Se crea la interfaz
print("\n" + "="*60)
print("             PROTOTIPO JUSTIA - APOYO LEGAL          ")
print("="*60)

pregunta_usuario = "¿Qué derechos tengo si soy víctima de acoso laboral?"

print(f"\nPregunta del Usuario: '{pregunta_usuario}'")
print("\nProcesando información...")

# Ejecución del pipeline
resultado = rag_pipeline.run(
    {
        "retriever": {"query": pregunta_usuario},
        "prompt_builder": {"query": pregunta_usuario}
    }
)

# Extrae la respuesta y los documentos
respuesta_ia = resultado["generator"]["replies"][0]
documentos_respuesta = resultado["retriever"]["documents"] if "retriever" in resultado else []

print("\n" + "-"*80)
print("RESPUESTA ENTREGADA AL USUARIO:")
print("-" * 80)
print(respuesta_ia.strip())
print("-" * 80)
