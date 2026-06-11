import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

np.random.seed(42)
random.seed(42)


# Se simulan los datos trabajando con las 4 áreas de derecho que hemos trabajado en aplicativos anteriores.
areas_derecho = ["Penal", "Civil", "Laboral", "Familia"]

plantillas = {
    "Penal": [
        "Denuncia formal por el delito de hurto calificado y agravado en establecimiento comercial.",
        "Se solicita la sustitución de la medida de aseguramiento intramural por detención domiciliaria.",
        "El indiciado fue capturado en flagrancia por tráfico, fabricación o porte de estupefacientes.",
        "Recurso de apelación contra la sentencia condenatoria alegando violación al debido proceso.",
        "Audiencia de imputación de cargos por la presunta comisión del delito de estafa agravada."
    ],
    "Civil": [
        "Demanda ejecutiva de mínima cuantía para el cobro de una letra de cambio vencida.",
        "Proceso de declaración de pertenencia por prescripción extraordinaria adquisitiva de dominio.",
        "Incumplimiento de contrato de compraventa de bien inmueble y solicitud de resolución contractual.",
        "Acción de responsabilidad civil extracontractual por daños materiales en accidente de tránsito.",
        "Restitución de inmueble arrendado por mora en el pago de los cánones de arrendamiento."
    ],
    "Laboral": [
        "Demanda ordinaria laboral para el reconocimiento y pago de prestaciones sociales y cesantías.",
        "Reclamación por despido injustificado e indemnización por terminación unilateral del contrato.",
        "Solicitud de reintegro por fuero sindical y estabilidad laboral reforzada de trabajador.",
        "Cobro judicial de recargos nocturnos, horas extras y dominicales no remunerados.",
        "Simulación de relación laboral mediante la firma sucesiva de contratos de prestación de servicios."
    ],
    "Familia": [
        "Demanda verbal sumaria para la fijación de cuota alimentaria y custodia del menor de edad.",
        "Proceso de cesación de efectos civiles de matrimonio católico y liquidación de sociedad conyugal.",
        "Demanda de impugnación de la paternidad legítima mediante solicitud de prueba de ADN.",
        "Medida de protección provisional ante la Comisaría de Familia por violencia intrafamiliar.",
        "Proceso de regulación de visitas y patria potestad promovido por el padre biológico."
    ]
}

# Crear los 100 fragmentos agregando algunas variaciones pequeñas
corpus_textos = []
etiquetas_reales = []

for area, frases in plantillas.items():
    for _ in range(25):
        frase_base = random.choice(frases)        
        variaciones = [
            f"El usuario solicita apoyo en: {frase_base}",
            f"Radicado urgente. {frase_base.lower()}",
            f"Consulta jurídica preliminar sobre {frase_base}"
        ]
        corpus_textos.append(random.choice(variaciones))
        etiquetas_reales.append(area)

df_justia = pd.DataFrame({"texto": corpus_textos, "categoria_real": etiquetas_reales})

# Se extraen los fragmentos semánticos (Sentence-BERT)
print("Cargando el modelo Sentence-BERT paraphrase-multilingual-MiniLM-L12-v2...")
model_sbert = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

print("Vectorizando los 100 fragmentos jurídicos...")
fragmentos = model_sbert.encode(df_justia['texto'].tolist(), show_progress_bar=True)


# Se ejecuta el agrupamiento(clustering) con K-Means para las 4 áreas base del derecho
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_justia['cluster'] = kmeans.fit_predict(fragmentos)

# Se reducen dimensiones con t-SNE para graficación 2D
tsne = TSNE(n_components=2, perplexity=15, random_state=42, max_iter=1000)
fragmentos_2d = tsne.fit_transform(fragmentos)

df_justia['tsne_x'] = fragmentos_2d[:, 0]
df_justia['tsne_y'] = fragmentos_2d[:, 1]

# Se prepara la figura a mostrar como gráfico
plt.figure(figsize=(14, 6))

# Se crea un gráfico de distribución según clusters de la IA
plt.subplot(1, 2, 1)
sns.scatterplot(
    data=df_justia, x='tsne_x', y='tsne_y', 
    hue='cluster', palette='Set1', s=100, alpha=0.8, edgecolor='w'
)
plt.title('A. Clusters de IA por K-Means', fontsize=12, fontweight='bold')
plt.xlabel('Dimensión t-SNE 1')
plt.ylabel('Dimensión t-SNE 2')

# Se crea un gráfico de distribución según las categorías
plt.subplot(1, 2, 2)
sns.scatterplot(
    data=df_justia, x='tsne_x', y='tsne_y', 
    hue='categoria_real', palette='Dark2', s=100, alpha=0.8, edgecolor='w'
)
plt.title('B. Distribución por Áreas del Derecho', fontsize=12, fontweight='bold')
plt.xlabel('Dimensión t-SNE 1')
plt.ylabel('Dimensión t-SNE 2')

plt.tight_layout()
plt.show()

# Matriz de convergencia (Para el análisis del informe)
print("\n=== Matriz de convergencias entre textos reales y clústeres de la IA ===")
matriz_confusion = pd.crosstab(df_justia['categoria_real'], df_justia['cluster'])
print(matriz_confusion)