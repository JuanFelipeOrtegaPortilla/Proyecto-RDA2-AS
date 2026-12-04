import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import(accuracy_score, confusion_matrix, classification_report)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score


#1. Configrar el generador de nuemeros aleatorios numpy
# La semilla permite obtener los mismos datos en cada ejecucion

generador = np.random.default_rng(42);

#2. Simular los 5000 clientes

cantidad_clientes = 5000; 

#Numero de compras realizadas durante el ultimo mes 
# Poisson genera cantidades enteras, Sumamos 1 para simullar
# unicamente clientes que han realizado al menos una compra 

compras_mes = generador.poisson(
    lam=4,
    size= cantidad_clientes
) + 1

# Precio promedio de los productos comprandos, antes del descuento
# Simulamos valores alrededor de $30 con desviacion de $12

precio_regular_promedio = generador.normal(
    loc=30,
    scale=12,
    size= cantidad_clientes
)

# Limitamos los precios al intervalo de $5 a $80

precio_regular_promedio = np.clip(
    precio_regular_promedio, 5 , 80
).round(2)

#3. Crear las categorias conocidas de nuestros clientes simulados 
# La variacion representa factores que no estamos midiendo

variacion= generador.normal(
    loc=0,
    scale=1.5,
    size = cantidad_clientes
)

#Supuesto del ejercicio: 
# mas compras y precios mayores aumenta la tendencia de ser Oro.

puntaje = (
    compras_mes + precio_regular_promedio /10 + variacion 
)

# 1 = Oro, 0= Plata 
categoria_oro = (puntaje > 8).astype(int)

#4. Organiazar los datos en una tabla 

datos = pd.DataFrame({
    "compras_mes": compras_mes,
    "precio_regular_promedio": precio_regular_promedio,
    "categoria_oro": categoria_oro

})

#5. Revisar los datos generados 
print("\nPRIMEROS 10 CLIENTES")
print(datos.head(10).to_string(index=False))

print("\nCANTIDAD TOTAL DE CLIENTES")
print(len(datos))

print("\nCLIENTES POR CATEGORÍA: 0 = PLATA, 1 = ORO")
print(datos["categoria_oro"].value_counts().sort_index())

print("\nVALORES FALTANTES POR COLUMNA")
print(datos.isna().sum())

# Separar las entradas y las respuestas que queremos predecir 

X = datos[["compras_mes", "precio_regular_promedio"]]
y = datos["categoria_oro"]

#Reservar el 20% de los clientes para la evalucion final 80% a 20%

X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
    X,
    y,
    test_size= 0.20,
    random_state=42,
    stratify=y
)
print("\nDIVISIÓN DE LOS DATOS")
print("Clientes para entrenamiento:", len(X_entrenamiento))
print("Clientes para prueba:", len(X_prueba))

print("\nPROPORCIONES EN ENTRENAMIENTO")
print(y_entrenamiento.value_counts(normalize=True).sort_index())

print("\nPROPORCIONES EN PRUEBA")
print(y_prueba.value_counts(normalize=True).sort_index())

#Aprender la media y la desviacion de cada columna
#utilizando unicamente los clientes de entrenamiento

escalador = StandardScaler()

X_entrenamiento_escalado = escalador.fit_transform(
    X_entrenamiento
)

#Aplicar la tranformacion a los clientes de prueba 
X_prueba_escalado = escalador.transform(X_prueba)

#Organizar algunos resultados para poder revisarlos 
vista_escalada = pd.DataFrame(
    X_entrenamiento_escalado,
    columns=X_entrenamiento.columns,
    index=X_entrenamiento.index
)

print("\nPRIMERAS 5 ENTRADAS DE ENTRENAMIENTO SIN ESCALAR")
print(X_entrenamiento.head())

print("\nLAS MISMAS 5 ENTRADAS ESCALADAS")
print(vista_escalada.head())


#Unir el escalado y el clasificador en un mismo proceso 
modelo = Pipeline([
    ("escalador", StandardScaler()),
    ("clasificador", LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=1000
    ))
])


#Crear cinco particiones con proporciones similares de Oro y Plata
validacion = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# "clasificador" es el nombre del paso del modelo dentro del pipeline.
# El doble guion bajo permite acceder a su hiperparámetro C.
parametros = {
    "clasificador__C" : [0.01, 0.1, 1, 10, 100]
}

#Comparar las configuraciones mediante exactitud promedio


busqueda = GridSearchCV(
    estimator=modelo,
    param_grid=parametros,
    scoring="accuracy",
    cv= validacion,
    refit=True
)

#Usar las entradas originales: el pipeline realiza el escalado
# dentro de cada particion de entrenamiento

busqueda.fit(X_entrenamiento, y_entrenamiento)

print("\nRESULTADOS DE VALIDACIÓN CRUZADA")

for configuracion, promedio in zip(
    busqueda.cv_results_["params"],
    busqueda.cv_results_["mean_test_score"]
):
    print(
        f"C = {configuracion['clasificador__C']:6g}"
        f" | Exactitud promedio: {promedio:.2%}"
    )
print("\nC SELECCIONADO")
print(busqueda.best_params_["clasificador__C"])

# Guardar el pipeline seleccionado y ajustado con los 4000 clientes
modelo = busqueda.best_estimator_

# COMPARACIÓN CON SVM LINEAL
# Se utilizan los mismos clientes de entrenamiento y prueba.
modelo_svm = Pipeline([
    ("escalador", StandardScaler()),
    ("clasificador", SVC(kernel="linear"))
])

parametros_svm = {
    "clasificador__C": [0.1, 1, 10]
}

busqueda_svm = GridSearchCV(
    estimator=modelo_svm,
    param_grid=parametros_svm,
    scoring="accuracy",
    cv=validacion,
    refit=True
)

busqueda_svm.fit(X_entrenamiento, y_entrenamiento)
modelo_svm = busqueda_svm.best_estimator_

print("\nRESULTADOS DE VALIDACIÓN CRUZADA — SVM LINEAL")
for configuracion, promedio in zip(
    busqueda_svm.cv_results_["params"],
    busqueda_svm.cv_results_["mean_test_score"]
):
    print(f"C = {configuracion['clasificador__C']:g} | Exactitud promedio: {promedio:.2%}")
print("C seleccionado para SVM:", busqueda_svm.best_params_["clasificador__C"])

#validacion para comprar los umbrales 
validacion_umbral=StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=123
)

#Para cada grupo reservado
#1. Buscar C usando los otros grupos
#2. Entrenar el pipeline y predeciel el grupo reservado
#Pasamos "busqueda", no "modelo", para que la seleccion dee c
#tambien quede dentro de cada entrenamiento

probabilidades_validacion = cross_val_predict(
    busqueda,
    X_entrenamiento,
    y_entrenamiento,
    cv = validacion_umbral,
    method="predict_proba"
)[:,1]

resultados = []
for umbral in [0.50,0.55,0.60,0.70,0.75,0.80,0.85,0.90]:
    predicciones_validacion=(
        probabilidades_validacion >= umbral

    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_entrenamiento,
        predicciones_validacion,
        labels=[0, 1]
    ).ravel()

    resultados.append({
        "umbral": umbral,
        "FP": fp,
        "FN": fn,
        "precision_oro": precision_score(
            y_entrenamiento,
            predicciones_validacion,
            zero_division=0
        ),
        "recall_oro": recall_score(
            y_entrenamiento,
            predicciones_validacion,
            zero_division=0
        ),
        "f1_oro": f1_score(
            y_entrenamiento,
            predicciones_validacion,
            zero_division=0
        ),
        "tasa_FP": fp / (fp + tn)
    })

# Mostrar una sola tabla, después de terminar el for.
tabla_umbrales = pd.DataFrame(resultados)
print("\nCOMPARACIÓN DE UMBRALES EN VALIDACIÓN")
print(tabla_umbrales.round(3).to_string(index=False))
# Estos umbrales se comparan como exploración sobre entrenamiento.
# La evaluación, gráfica y consulta de Regresión Logística mantienen el 50 %.
print("Umbral mantenido en la aplicación: 50 %")





# Consultar los pesos del modelo seleccionado por validación cruzada.
clasificador = modelo.named_steps["clasificador"]

print("\nPARÁMETROS DEL MODELO SELECCIONADO")
print("Peso de compras:", clasificador.coef_[0, 0])
print("Peso del precio:", clasificador.coef_[0, 1])
print("Término independiente:", clasificador.intercept_[0])
print("Iteraciones utilizadas:", clasificador.n_iter_[0])

# Predecir las categorías de los 1000 clientes reservados
# El pipeline aplica automaticamente el escalado aprendido 

predicciones = modelo.predict(X_prueba)
print("\nEVALUACIÓN FINAL EN PRUEBA")

exactitud = accuracy_score(y_prueba, predicciones)
print(f"Exactitud: {exactitud:.2%}")

print("\nMATRIZ DE CONFUSIÓN")
print("Filas: categoría real | Columnas: categoría predicha")
print("Orden: Plata, Oro")

matriz = confusion_matrix(
    y_prueba,
    predicciones,
    labels=[0,1]
)
print(matriz)
# Matriz a la izquierda y frontera de decisión a la derecha.
fig, ejes_logistica = plt.subplots(1, 2, figsize=(13, 5))
ax = ejes_logistica[0]

visualizacion = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Plata", "Oro"]
)

visualizacion.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title("Matriz de confusión — Regresión Logística")
ax.set_xlabel("Categoría predicha")
ax.set_ylabel("Categoría real")

plt.tight_layout()

print("\nREPORTE DE CLASIFICACIÓN")
print(classification_report(
    y_prueba,
    predicciones,
    labels=[0, 1],
    target_names=["Plata", "Oro"],
    digits=3,
    zero_division=0
))







# EVALUACIÓN FINAL DE SVM Y COMPARACIÓN DE MODELOS
predicciones_svm = modelo_svm.predict(X_prueba)
matriz_svm = confusion_matrix(y_prueba, predicciones_svm, labels=[0, 1])

print("\nMATRIZ DE CONFUSIÓN — SVM LINEAL")
print(matriz_svm)
print("\nREPORTE DE CLASIFICACIÓN — SVM LINEAL")
print(classification_report(
    y_prueba, predicciones_svm,
    labels=[0, 1], target_names=["Plata", "Oro"],
    digits=3, zero_division=0
))

comparacion = pd.DataFrame({
    "Modelo": ["Regresión Logística", "SVM lineal"],
    "Mejor C": [busqueda.best_params_["clasificador__C"],
                busqueda_svm.best_params_["clasificador__C"]],
    "Exactitud CV": [busqueda.best_score_, busqueda_svm.best_score_],
    "Exactitud prueba": [exactitud, accuracy_score(y_prueba, predicciones_svm)],
    "Precision Oro": [precision_score(y_prueba, predicciones, zero_division=0),
                      precision_score(y_prueba, predicciones_svm, zero_division=0)],
    "Recall Oro": [recall_score(y_prueba, predicciones, zero_division=0),
                   recall_score(y_prueba, predicciones_svm, zero_division=0)],
    "F1 Oro": [f1_score(y_prueba, predicciones, zero_division=0),
               f1_score(y_prueba, predicciones_svm, zero_division=0)]
})
print("\nCOMPARACIÓN FINAL: MÉTRICAS ENTRE 0 Y 1")
print(comparacion.round(4).to_string(index=False))
# Ambas configuraciones se seleccionaron por validación, no por prueba.


#6. Visulaizar los clientes segun su categoria

clientes_plata = datos[datos["categoria_oro"]==0]
clientes_oro = datos[datos["categoria_oro"]==1]

# Dibujar la frontera en el segundo panel de la misma figura.
plt.sca(ejes_logistica[1])
plt.scatter(
    clientes_plata["compras_mes"],
    clientes_plata["precio_regular_promedio"],
    color="steelblue",
    label="Plata",
    alpha=0.7

)
plt.scatter(
    clientes_oro["compras_mes"],
    clientes_oro["precio_regular_promedio"],
    color="darkorange",
    label="Oro",
    alpha=0.7
)

eje_compras = np.linspace(
    datos["compras_mes"].min(),
    datos["compras_mes"].max(),
    200
)

eje_precios = np.linspace(
    datos["precio_regular_promedio"].min(),
    datos["precio_regular_promedio"].max(),
    200
)

xx, yy = np.meshgrid(eje_compras, eje_precios)
puntos  = pd.DataFrame({
    "compras_mes": xx.ravel(),
    "precio_regular_promedio": yy.ravel()
})

#La columna 1 corresponde a la clase Oro, codificada como 1 
probabilidades_oro = modelo.predict_proba(puntos)[:,1]
probabilidades_oro = probabilidades_oro.reshape(xx.shape)

#Dibujar los puntos donde la probabilidad estimada de Oro es 50%
plt.contour(
    xx,
    yy,
    probabilidades_oro,
    levels=[0.5],
    colors="black",
    linewidths=2
)
# Agregar una referencia de la línea en la leyenda.
plt.plot(
    [], [],
    color="black",
    label="Frontera: P(Oro) = 50 %"
)

plt.xlabel("Número de compras en el último mes")
plt.ylabel("Precio regular promedio ($)")
plt.title("Regresión Logística: frontera de decisión")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(range(1, int(datos["compras_mes"].max()) + 1))
plt.tight_layout()
fig.savefig("regresion_logistica.png", dpi=300, bbox_inches="tight")

# MATRIZ Y FRONTERA DE SVM LINEAL
fig_svm, ejes_svm = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay(matriz_svm, display_labels=["Plata", "Oro"]).plot(
    ax=ejes_svm[0], cmap="Blues", values_format="d", colorbar=False
)
ejes_svm[0].set_title("Matriz de confusión — SVM lineal")
ejes_svm[0].set_xlabel("Categoría predicha")
ejes_svm[0].set_ylabel("Categoría real")

# SVM separa las clases con el valor cero de decision_function.
# El margen de SVM no es una probabilidad de Oro.
regiones_svm = modelo_svm.predict(puntos).reshape(xx.shape)
margen_svm = modelo_svm.decision_function(puntos).reshape(xx.shape)
ejes_svm[1].contourf(
    xx, yy, regiones_svm, levels=[-0.5, 0.5, 1.5],
    colors=["lightblue", "moccasin"], alpha=0.6
)
ejes_svm[1].contour(xx, yy, margen_svm, levels=[0], colors="black", linewidths=2)
for clase, color, nombre in [(0, "steelblue", "Plata"), (1, "darkorange", "Oro")]:
    filas = X_prueba.loc[y_prueba == clase]
    ejes_svm[1].scatter(
        filas["compras_mes"], filas["precio_regular_promedio"],
        color=color, label=nombre, s=15, alpha=0.6
    )
ejes_svm[1].set_title("Frontera de decisión — SVM lineal")
ejes_svm[1].set_xlabel("Compras del último mes")
ejes_svm[1].set_ylabel("Precio regular promedio ($)")
ejes_svm[1].legend()
fig_svm.tight_layout()
fig_svm.savefig("svm_lineal.png", dpi=300, bbox_inches="tight")
plt.show()

def evaluar_cliente():
    while True:
        entrada = input(
            "\nNúmero de compras del último mes "
            "(o escribe 'salir'): "
        ).strip()

        if entrada.lower() == "salir":
            break

        try:
            compras = int(entrada)

            precio = float(
                input("Precio regular promedio ($): ")
                .replace(",", ".")
            )

        except ValueError:
            print("Ingresa compras enteras y un precio numérico.")
            continue

        if compras < 1 or not np.isfinite(precio) or precio <= 0:
            print("Ingresa al menos una compra y un precio positivo.")
            continue

        fuera_de_rango = (
            compras < X_entrenamiento["compras_mes"].min()
            or compras > X_entrenamiento["compras_mes"].max()
            or precio < X_entrenamiento["precio_regular_promedio"].min()
            or precio > X_entrenamiento["precio_regular_promedio"].max()
        )
        if fuera_de_rango:
            print("Datos fuera del rango de entrenamiento. No se emitirá una predicción.")
            continue

        cliente = pd.DataFrame({
            "compras_mes": [compras],
            "precio_regular_promedio": [precio]
        })

        categoria = modelo.predict(cliente)[0]
        probabilidad = modelo.predict_proba(cliente)[0, 1]

        print(f"\nProbabilidad estimada de Oro: {probabilidad:.2%}")

        if categoria == 1:
            print("Categoría predicha: Oro")
            print("Acción: ofrecer información sobre beneficios Oro.")
        else:
            print("Categoría predicha: Plata")
            print("Acción: ofrecer una promoción para la próxima compra.")




try:
    evaluar_cliente()
except (EOFError, KeyboardInterrupt):
    print("\nConsulta finalizada.")