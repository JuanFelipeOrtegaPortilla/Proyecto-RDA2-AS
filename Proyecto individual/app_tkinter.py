"""Proyecto 5: consulta de membresía con Tkinter. Ejecutar: py app_tkinter.py"""
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


VARIABLES = ["compras_mes", "precio_regular_promedio"]
UMBRAL = 0.50


def entrenar_modelos():
    """Reproduce los datos y el entrenamiento del algoritmo revisado."""
    generador = np.random.default_rng(42)
    cantidad = 5000
    compras = generador.poisson(lam=4, size=cantidad) + 1
    precios = generador.normal(loc=30, scale=12, size=cantidad)
    precios = np.clip(precios, 5, 80).round(2)
    variacion = generador.normal(loc=0, scale=1.5, size=cantidad)
    # Regla de simulación; en una tienda real se necesitan etiquetas reales.
    oro = (compras + precios / 10 + variacion > 8).astype(int)
    datos = pd.DataFrame({VARIABLES[0]: compras, VARIABLES[1]: precios,
                          "categoria_oro": oro})
    X_train, X_test, y_train, y_test = train_test_split(
        datos[VARIABLES], datos["categoria_oro"],
        test_size=0.20, stratify=datos["categoria_oro"], random_state=42
    )
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados = {}
    configuraciones = [
        ("Regresión Logística", LogisticRegression(solver="lbfgs", max_iter=1000),
         [0.01, 0.1, 1, 10, 100]),
        ("SVM lineal", SVC(kernel="linear"), [0.1, 1, 10]),
    ]
    for nombre, clasificador, valores_c in configuraciones:
        pipeline = Pipeline([("escalador", StandardScaler()),
                             ("clasificador", clasificador)])
        busqueda = GridSearchCV(pipeline, {"clasificador__C": valores_c},
                                scoring="accuracy", cv=validacion, refit=True)
        busqueda.fit(X_train, y_train)
        modelo = busqueda.best_estimator_
        predicciones = modelo.predict(X_test)
        resultados[nombre] = {
            "modelo": modelo,
            "C": busqueda.best_params_["clasificador__C"],
            "cv": busqueda.best_score_,
            "exactitud": accuracy_score(y_test, predicciones),
            "matriz": confusion_matrix(y_test, predicciones, labels=[0, 1]),
            "reporte": classification_report(
                y_test, predicciones, labels=[0, 1],
                target_names=["Plata", "Oro"], digits=3, zero_division=0),
        }
    return {"resultados": resultados, "datos": datos,
            "X_train": X_train, "X_test": X_test, "y_test": y_test}


def predecir_cliente(estado, compras_texto, precio_texto):
    """Valida las entradas y consulta Regresión Logística, sin reentrenar."""
    try:
        compras = int(compras_texto.strip())
        precio = float(precio_texto.strip().replace(",", "."))
    except (ValueError, OverflowError):
        raise ValueError("Ingresa un número entero de compras y un precio numérico.") from None
    if compras < 1 or not np.isfinite(precio) or precio <= 0:
        raise ValueError("Ingresa al menos una compra y un precio positivo y finito.")
    entrenamiento = estado["X_train"]
    minimo = entrenamiento.min()
    maximo = entrenamiento.max()
    if not (minimo.iloc[0] <= compras <= maximo.iloc[0]
            and minimo.iloc[1] <= precio <= maximo.iloc[1]):
        raise ValueError(
            "Datos fuera del rango de entrenamiento.\n"
            f"Compras: {int(minimo.iloc[0])} a {int(maximo.iloc[0])}.\n"
            f"Precio regular promedio: ${minimo.iloc[1]:.2f} a ${maximo.iloc[1]:.2f}.\n"
            "No se emitirá una predicción para estos datos."
        )
    cliente = pd.DataFrame([[compras, precio]], columns=VARIABLES)
    modelo = estado["resultados"]["Regresión Logística"]["modelo"]
    probabilidad = float(modelo.predict_proba(cliente)[0, 1])
    categoria = "Oro" if probabilidad >= UMBRAL else "Plata"
    return categoria, probabilidad


def crear_figura(estado, nombre):
    """Matriz y frontera juntas; los puntos son los 1000 clientes de prueba."""
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay

    resultado = estado["resultados"][nombre]
    modelo = resultado["modelo"]
    figura = Figure(figsize=(11, 4.6), dpi=100, layout="constrained")
    matriz_ax, frontera_ax = figura.subplots(1, 2)
    ConfusionMatrixDisplay(resultado["matriz"], display_labels=["Plata", "Oro"]).plot(
        ax=matriz_ax, cmap="Blues", colorbar=False, values_format="d")
    matriz_ax.set(title=f"Matriz de confusión — {nombre}",
                  xlabel="Categoría predicha", ylabel="Categoría real")
    entrenamiento = estado["X_train"]
    x, y = np.meshgrid(
        np.linspace(entrenamiento.iloc[:, 0].min(), entrenamiento.iloc[:, 0].max(), 180),
        np.linspace(entrenamiento.iloc[:, 1].min(), entrenamiento.iloc[:, 1].max(), 180))
    malla = pd.DataFrame({VARIABLES[0]: x.ravel(), VARIABLES[1]: y.ravel()})
    if nombre == "Regresión Logística":
        valores = modelo.predict_proba(malla)[:, 1].reshape(x.shape)
        nivel, leyenda = UMBRAL, "Frontera: P(Oro) = 50 %"
    else:
        # El margen de SVM no es una probabilidad.
        valores = modelo.decision_function(malla).reshape(x.shape)
        nivel, leyenda = 0, "Frontera: margen SVM = 0"
    frontera_ax.contourf(x, y, (valores >= nivel).astype(int),
                        levels=[-0.5, 0.5, 1.5],
                        colors=["lightblue", "moccasin"], alpha=0.5)
    frontera_ax.contour(x, y, valores, levels=[nivel], colors="black", linewidths=2)
    for clase, color, etiqueta in [(0, "steelblue", "Plata"), (1, "darkorange", "Oro")]:
        filas = estado["X_test"].loc[estado["y_test"] == clase]
        frontera_ax.scatter(filas.iloc[:, 0], filas.iloc[:, 1],
                            s=13, color=color, label=etiqueta, alpha=0.6)
    frontera_ax.plot([], [], color="black", label=leyenda)
    frontera_ax.set(title=f"Frontera de decisión — {nombre}",
                    xlabel="Compras del último mes", ylabel="Precio regular promedio ($)")
    frontera_ax.legend(fontsize=8)
    return figura


class Aplicacion(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Proyecto 5 | Membresías Plata y Oro")
        self.geometry("770x640")
        self.minsize(680, 600)
        self.estado = None
        self.evaluacion = None
        self.buzon = queue.Queue()
        self.compras = tk.StringVar()
        self.precio = tk.StringVar()
        self.mensaje_estado = tk.StringVar(value="Entrenando con 5000 clientes simulados…")
        self.categoria = tk.StringVar(value="Ingresa los datos del cliente")
        self.probabilidad = tk.StringVar(value="")
        self.accion = tk.StringVar(value="")
        self.aviso = tk.StringVar(value="")
        self.construir_interfaz()
        # El entrenamiento va en otro hilo; solo el hilo principal actualiza Tkinter.
        threading.Thread(target=self.entrenar_en_segundo_plano, daemon=True).start()
        self.after(150, self.revisar_entrenamiento)

    def construir_interfaz(self):
        estilo = ttk.Style(self)
        estilo.configure("Titulo.TLabel", font=("Segoe UI", 22, "bold"))
        estilo.configure("Resultado.TLabel", font=("Segoe UI", 22, "bold"))
        estilo.configure("TButton", padding=8)
        principal = ttk.Frame(self, padding=24)
        principal.pack(fill="both", expand=True)
        ttk.Label(principal, text="Consulta de membresía", style="Titulo.TLabel").pack(anchor="w")
        ttk.Label(principal, text="Predice Plata u Oro con Regresión Logística.").pack(anchor="w", pady=(4, 16))
        formulario = ttk.LabelFrame(principal, text="Datos del cliente", padding=16)
        formulario.pack(fill="x")
        ttk.Label(formulario, text="Número de compras en el último mes").pack(anchor="w")
        self.entrada_compras = ttk.Entry(formulario, textvariable=self.compras, font=("Segoe UI", 12))
        self.entrada_compras.pack(fill="x", pady=(5, 12))
        ttk.Label(formulario, text="Precio regular promedio de las compras ($), antes del descuento").pack(anchor="w")
        ttk.Entry(formulario, textvariable=self.precio, font=("Segoe UI", 12)).pack(fill="x", pady=(5, 12))
        botones = ttk.Frame(formulario)
        botones.pack(anchor="w")
        self.boton_predecir = ttk.Button(botones, text="Predecir membresía", command=self.predecir, state="disabled")
        self.boton_predecir.pack(side="left", padx=(0, 8))
        ttk.Button(botones, text="Limpiar", command=self.limpiar).pack(side="left")
        ttk.Label(principal, textvariable=self.mensaje_estado, wraplength=690).pack(anchor="w", pady=14)
        resultado = ttk.LabelFrame(principal, text="Predicción", padding=16)
        resultado.pack(fill="x")
        self.etiqueta_categoria = ttk.Label(resultado, textvariable=self.categoria, style="Resultado.TLabel")
        self.etiqueta_categoria.pack(anchor="w")
        ttk.Label(resultado, textvariable=self.probabilidad).pack(anchor="w", pady=8)
        ttk.Label(resultado, textvariable=self.accion, wraplength=650).pack(anchor="w")
        ttk.Label(resultado, textvariable=self.aviso, foreground="#995e00", wraplength=650).pack(anchor="w", pady=(10, 0))
        self.boton_evaluacion = ttk.Button(principal, text="Ver evaluación y gráficas", command=self.ver_evaluacion, state="disabled")
        self.boton_evaluacion.pack(anchor="w", pady=16)
        ttk.Label(principal, text="Demostración académica con datos simulados · Umbral Oro: 50 %\n"
                  "El precio promedio describe el historial; no es el importe de una compra nueva.",
                  foreground="#555555", wraplength=690).pack(anchor="w")
        self.bind("<Return>", lambda evento: self.predecir())

    def entrenar_en_segundo_plano(self):
        try:
            self.buzon.put((True, entrenar_modelos()))
        except Exception as error:
            self.buzon.put((False, str(error)))

    def revisar_entrenamiento(self):
        try:
            correcto, contenido = self.buzon.get_nowait()
        except queue.Empty:
            self.after(150, self.revisar_entrenamiento)
            return
        if not correcto:
            self.mensaje_estado.set("No se pudo completar el entrenamiento.")
            messagebox.showerror("Error de entrenamiento", contenido, parent=self)
            return
        self.estado = contenido
        rango = contenido["X_train"]
        self.mensaje_estado.set(
            "Modelo listo · Entrenamiento: 4000 clientes · Prueba: 1000 clientes\n"
            f"Rango admitido: {int(rango.iloc[:, 0].min())}–{int(rango.iloc[:, 0].max())} compras "
            f"y ${rango.iloc[:, 1].min():.2f}–${rango.iloc[:, 1].max():.2f} de precio promedio.")
        self.boton_predecir.configure(state="normal")
        self.boton_evaluacion.configure(state="normal")
        self.entrada_compras.focus_set()

    def limpiar(self):
        self.compras.set("")
        self.precio.set("")
        self.categoria.set("Ingresa los datos del cliente")
        self.etiqueta_categoria.configure(foreground="#333333")
        self.probabilidad.set("")
        self.accion.set("")
        self.aviso.set("")
        self.entrada_compras.focus_set()

    def predecir(self):
        if self.estado is None:
            return
        # Quitar la predicción anterior si la nueva entrada no es válida.
        self.categoria.set("Sin predicción")
        self.etiqueta_categoria.configure(foreground="#333333")
        self.probabilidad.set("")
        self.accion.set("")
        self.aviso.set("")
        try:
            categoria, probabilidad = predecir_cliente(self.estado, self.compras.get(), self.precio.get())
        except ValueError as error:
            messagebox.showwarning("Revisa los datos", str(error), parent=self)
            return
        self.categoria.set(f"Membresía predicha: {categoria}")
        self.etiqueta_categoria.configure(foreground="#946500" if categoria == "Oro" else "#526373")
        self.probabilidad.set(f"Probabilidad Oro: {probabilidad:.2%}   |   Plata: {1-probabilidad:.2%}")
        self.accion.set("Acción: ofrecer información sobre beneficios Oro." if categoria == "Oro"
                        else "Acción: ofrecer una promoción para la próxima compra.")
        if abs(probabilidad - UMBRAL) < 0.05:
            self.aviso.set("Probabilidad cercana al umbral del 50 %: la clasificación tiene mayor incertidumbre.")

    def ver_evaluacion(self):
        if self.estado is None:
            return
        if self.evaluacion is not None and self.evaluacion.winfo_exists():
            self.evaluacion.lift()
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.evaluacion = tk.Toplevel(self)
        self.evaluacion.title("Evaluación sobre 1000 clientes de prueba")
        self.evaluacion.geometry("1160x780")
        self.evaluacion.minsize(900, 650)
        pestanas = ttk.Notebook(self.evaluacion)
        pestanas.pack(fill="both", expand=True, padx=8, pady=8)
        for nombre, resultado in self.estado["resultados"].items():
            pagina = ttk.Frame(pestanas)
            pestanas.add(pagina, text=nombre)
            ttk.Label(pagina, text=f"C seleccionado: {resultado['C']:g}   |   Exactitud CV: {resultado['cv']:.2%}"
                      f"   |   Exactitud en prueba: {resultado['exactitud']:.2%}", padding=8).pack(anchor="w")
            figura = crear_figura(self.estado, nombre)
            canvas = FigureCanvasTkAgg(figura, master=pagina)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            barra = NavigationToolbar2Tk(canvas, pagina, pack_toolbar=False)
            barra.update()
            barra.pack(fill="x")
            texto = tk.Text(pagina, height=9, font=("Consolas", 10), wrap="none")
            texto.pack(fill="x", padx=8, pady=8)
            texto.insert("1.0", resultado["reporte"])
            texto.configure(state="disabled")
            # Mantener las referencias mientras la ventana está abierta.
            pagina.canvas = canvas
            pagina.barra = barra


if __name__ == "__main__":
    Aplicacion().mainloop()
