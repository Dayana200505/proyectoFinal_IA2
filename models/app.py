"""Interfaz de mapa para evaluar ubicaciones de emprendimientos cerca de la UMSS."""

import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from openpyxl import load_workbook


DIRECTORIO = Path(__file__).resolve().parent
RUTA_EXCEL = DIRECTORIO / "Dataset_RNN_Negocios_UMSS.xlsx"
if not RUTA_EXCEL.exists():
    RUTA_EXCEL = DIRECTORIO / "data" / "Dataset_RNN_Negocios_UMSS.xlsx"
RUTA_MODELO = DIRECTORIO / "modelo_rnn.keras"
RUTA_NORMALIZACION = DIRECTORIO / "normalizacion.json"

CAMPUS_LAT = -17.3927
CAMPUS_LON = -66.1480
RADIO_TIERRA_M = 6_371_000.0
COLORES_TIPO = {
    "Fotocopias / Impresiones": "#1f77b4",
    "Comida": "#d62728",
    "Bebidas / Café": "#8c564b",
    "Librería / Papelería": "#2ca02c",
    "Salud": "#e377c2",
    "Tecnología": "#9467bd",
    "Tienda": "#ff7f0e",
    "Ropa / Accesorios": "#17becf",
    "Servicios": "#7f7f7f",
    "Otro": "#bcbd22",
}
FRANJAS = (
    "peat15_manana",
    "peat15_mediodia",
    "peat15_tarde",
    "peat15_noche",
)
CARACTERISTICAS_NUMERICAS = (
    "peatones_15min",
    "peat_pct_dia",
    "dist_parada_m",
    "dist_campus_m",
    "competidores_100m_calc",
    "negocios_100m_calc",
)


def _leer_filas(hoja, fila_encabezados=1):
    """Convierte una hoja en filas de diccionarios sin depender de pandas."""
    filas = hoja.iter_rows(min_row=fila_encabezados, values_only=True)
    encabezados = next(filas, None)
    if not encabezados:
        return []
    nombres = [str(nombre).strip() if nombre is not None else "" for nombre in encabezados]
    return [
        {
            nombres[indice]: valor
            for indice, valor in enumerate(fila)
            if indice < len(nombres) and nombres[indice]
        }
        for fila in filas
        if any(valor is not None for valor in fila)
    ]


def cargar_datos_excel(ruta):
    """Carga las hojas Negocios y Zonas desde el archivo indicado."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el Excel: {ruta}. Colócalo junto a app.py "
            "o dentro de la carpeta data."
        )
    libro = load_workbook(ruta, data_only=True, read_only=True)
    try:
        faltantes = [nombre for nombre in ("Negocios", "Zonas") if nombre not in libro.sheetnames]
        if faltantes:
            raise ValueError("Faltan hojas en el Excel: " + ", ".join(faltantes))
        negocios = _leer_filas(libro["Negocios"])
        # En este archivo la tabla de Zonas comienza en la tercera fila.
        zonas = _leer_filas(libro["Zonas"], fila_encabezados=3)
    finally:
        libro.close()

    requeridas = (
        "zona_id",
        "tipo_grupo",
        "latitud",
        "longitud",
        "dist_parada_m",
        *FRANJAS,
    )
    if not negocios:
        raise ValueError("La hoja 'Negocios' no contiene registros.")
    for numero, negocio in enumerate(negocios, start=2):
        faltantes = [campo for campo in requeridas if campo not in negocio]
        if faltantes:
            raise ValueError(
                f"Faltan columnas en la fila {numero} de 'Negocios': "
                + ", ".join(faltantes)
            )
        try:
            for campo in ("latitud", "longitud", "dist_parada_m", *FRANJAS):
                negocio[campo] = float(negocio[campo])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Hay coordenadas o valores numéricos no válidos en la fila {numero}."
            ) from error
        if not math.isfinite(negocio["latitud"]) or not math.isfinite(negocio["longitud"]):
            raise ValueError(f"Coordenadas no válidas en la fila {numero} de 'Negocios'.")
        if negocio["tipo_grupo"] not in COLORES_TIPO:
            raise ValueError(
                f"Tipo de emprendimiento no reconocido en la fila {numero}: "
                f"{negocio['tipo_grupo']!r}."
            )
    return negocios, zonas


def distancia_metros(latitud, longitud, latitudes, longitudes):
    """Calcula distancias geográficas mediante la fórmula de Haversine."""
    lat1 = np.radians(float(latitud))
    lon1 = np.radians(float(longitud))
    lat2 = np.radians(np.asarray(latitudes, dtype=np.float64))
    lon2 = np.radians(np.asarray(longitudes, dtype=np.float64))
    diferencia_lat = lat2 - lat1
    diferencia_lon = lon2 - lon1
    a = (
        np.sin(diferencia_lat / 2.0) ** 2
        + math.cos(lat1) * np.cos(lat2) * np.sin(diferencia_lon / 2.0) ** 2
    )
    return RADIO_TIERRA_M * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def construir_secuencia(latitud, longitud, tipo, negocios, indices_tipo):
    """Estima las variables de los cuatro pasos en una ubicación elegida."""
    latitudes = np.asarray([fila["latitud"] for fila in negocios])
    longitudes = np.asarray([fila["longitud"] for fila in negocios])
    distancias = distancia_metros(latitud, longitud, latitudes, longitudes)

    # Se ponderan los conteos de peatones de hasta 500 m por cercanía.
    cercanos = np.flatnonzero(distancias <= 500.0)
    if not len(cercanos):
        cercanos = np.argsort(distancias)[: min(5, len(distancias))]
    pesos = 1.0 / np.maximum(distancias[cercanos], 25.0)
    peatones = []
    for franja in FRANJAS:
        valores = np.asarray([negocios[i][franja] for i in cercanos], dtype=np.float64)
        peatones.append(float(np.average(valores, weights=pesos)))
    total_peatones = float(sum(peatones))
    porcentajes = [
        valor / total_peatones if total_peatones > 0 else 0.0
        for valor in peatones
    ]

    dentro_100 = distancias <= 100.0
    competidores = sum(
        1
        for indice, negocio in enumerate(negocios)
        if dentro_100[indice] and negocio["tipo_grupo"] == tipo
    )
    negocios_cercanos = int(np.count_nonzero(dentro_100))
    negocio_mas_cercano = int(np.argmin(distancias))
    dist_parada = negocios[negocio_mas_cercano]["dist_parada_m"]
    dist_campus = float(
        distancia_metros(latitud, longitud, [CAMPUS_LAT], [CAMPUS_LON])[0]
    )

    secuencia = np.column_stack(
        (
            peatones,
            porcentajes,
            np.full(4, dist_parada),
            np.full(4, dist_campus),
            np.full(4, competidores),
            np.full(4, negocios_cercanos),
        )
    ).astype(np.float32)
    indice_tipo = indices_tipo.index(tipo)
    tipo_one_hot = np.eye(len(indices_tipo), dtype=np.float32)[indice_tipo]
    tipo_repetido = np.repeat(tipo_one_hot[np.newaxis, :], 4, axis=0)
    return np.concatenate((secuencia, tipo_repetido), axis=1), float(np.min(distancias))


class Aplicacion:
    """Gestiona el mapa, la selección de puntos y las predicciones."""

    def __init__(self, ventana):
        self.ventana = ventana
        self.ventana.title("Evaluación de emprendimientos - UMSS")
        self.ventana.geometry("1240x820")
        self.ventana.minsize(1000, 680)

        self.negocios, self.filas_zonas = cargar_datos_excel(RUTA_EXCEL)
        if not RUTA_MODELO.exists() or not RUTA_NORMALIZACION.exists():
            raise FileNotFoundError(
                "Faltan modelo_rnn.keras o normalizacion.json. "
                "Ejecuta primero: python entrenar.py"
            )
        try:
            import tensorflow as tf
        except ImportError as error:
            raise RuntimeError(
                "No se encontró TensorFlow. Instala las dependencias con "
                "'pip install -r requirements.txt'."
            ) from error
        try:
            self.modelo = tf.keras.models.load_model(RUTA_MODELO)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"No se pudo cargar el modelo: {error}") from error
        try:
            self.parametros = json.loads(RUTA_NORMALIZACION.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"No se pudo leer normalizacion.json: {error}") from error
        self.tipos = self.parametros.get("categorias_tipo_grupo", [])
        self.media = np.asarray(self.parametros.get("media", []), dtype=np.float32)
        self.desviacion = np.asarray(
            self.parametros.get("desviacion", []), dtype=np.float32
        )
        if (
            not self.tipos
            or self.media.shape != (len(CARACTERISTICAS_NUMERICAS),)
            or self.desviacion.shape != self.media.shape
            or not np.isfinite(self.media).all()
            or not np.isfinite(self.desviacion).all()
            or np.any(self.desviacion <= 0)
        ):
            raise ValueError("Los parámetros de normalización tienen un formato inválido.")
        if self.tipos != list(COLORES_TIPO):
            raise ValueError(
                "Las categorías del modelo no coinciden con las categorías de la aplicación."
            )
        forma_esperada = (
            4,
            len(CARACTERISTICAS_NUMERICAS) + len(self.tipos),
        )
        if tuple(self.modelo.input_shape[1:]) != forma_esperada:
            raise ValueError(
                "La forma de entrada del modelo no coincide con las características "
                "de la aplicación."
            )

        self.limites = self._calcular_limites()
        self.centroides = self._calcular_centroides()
        self.punto_elegido = None
        self.marcador_elegido = None
        self.circulos_alternativos = []
        self.iconos_tipo = {}
        self.icono_seleccion = None
        self.mapa = None
        self._crear_interfaz()

    def _calcular_limites(self):
        """Calcula el cuadro de navegación con 300 m de margen."""
        latitudes = np.asarray([fila["latitud"] for fila in self.negocios])
        longitudes = np.asarray([fila["longitud"] for fila in self.negocios])
        margen_lat = 300.0 / 111_320.0
        latitud_media = float(np.mean(latitudes))
        margen_lon = 300.0 / (111_320.0 * math.cos(math.radians(latitud_media)))
        return (
            float(np.min(latitudes) - margen_lat),
            float(np.max(latitudes) + margen_lat),
            float(np.min(longitudes) - margen_lon),
            float(np.max(longitudes) + margen_lon),
        )

    def _calcular_centroides(self):
        """Obtiene el centro de las coordenadas disponibles para cada zona."""
        por_zona = {}
        for negocio in self.negocios:
            por_zona.setdefault(str(negocio["zona_id"]), []).append(negocio)
        nombres_calle = {
            str(fila.get("zona_id")): str(fila.get("calle") or fila.get("zona_id"))
            for fila in self.filas_zonas
            if fila.get("zona_id") is not None
        }
        centroides = []
        for zona_id, filas in por_zona.items():
            centroides.append(
                {
                    "zona_id": zona_id,
                    "nombre": f"{nombres_calle.get(zona_id, zona_id)} ({zona_id})",
                    "latitud": float(np.mean([fila["latitud"] for fila in filas])),
                    "longitud": float(np.mean([fila["longitud"] for fila in filas])),
                }
            )
        return centroides

    def _crear_interfaz(self):
        try:
            from tkintermapview import TkinterMapView
        except ImportError as error:
            raise RuntimeError(
                "No se encontró tkintermapview. Instala las dependencias con "
                "'pip install -r requirements.txt'."
            ) from error

        contenedor = ttk.Frame(self.ventana, padding=8)
        contenedor.pack(fill="both", expand=True)
        panel = ttk.Frame(contenedor, width=330, padding=(4, 4, 12, 4))
        panel.pack(side="left", fill="y")
        panel.pack_propagate(False)
        zona_mapa = ttk.Frame(contenedor)
        zona_mapa.pack(side="right", fill="both", expand=True)

        ttk.Label(
            panel,
            text="Evaluar ubicación",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w", pady=(4, 12))
        ttk.Label(panel, text="Tipo de emprendimiento:").pack(anchor="w")
        self.tipo_seleccionado = tk.StringVar(value=self.tipos[0])
        self.desplegable = ttk.Combobox(
            panel,
            textvariable=self.tipo_seleccionado,
            values=self.tipos,
            state="readonly",
        )
        self.desplegable.pack(fill="x", pady=(4, 10))
        ttk.Button(panel, text="Evaluar", command=self.evaluar).pack(fill="x")
        ttk.Button(panel, text="Limpiar", command=self.limpiar).pack(
            fill="x", pady=(6, 12)
        )

        self.resultado = tk.Label(
            panel,
            text="Haz clic en el mapa para elegir una ubicación.",
            justify="left",
            anchor="nw",
            wraplength=300,
            font=("Segoe UI", 10),
        )
        self.detalle_hover = tk.Label(
            panel,
            text="Pasa el cursor sobre un punto para ver su información.",
            justify="left",
            anchor="nw",
            wraplength=300,
            font=("Segoe UI", 9),
            fg="#555555",
        )
        self.detalle_hover.pack(fill="x", pady=(0, 8))
        self.resultado.pack(fill="x", pady=(0, 12))

        leyenda = ttk.LabelFrame(panel, text="Tipos de negocio en el mapa", padding=6)
        leyenda.pack(fill="x", pady=(0, 6))
        for tipo in self.tipos:
            fila = ttk.Frame(leyenda)
            fila.pack(fill="x", pady=1)
            muestra = tk.Label(
                fila,
                text="  ",
                background=COLORES_TIPO[tipo],
                relief="solid",
                borderwidth=1,
            )
            muestra.pack(side="left", padx=(0, 6))
            ttk.Label(fila, text=tipo, wraplength=260).pack(side="left", anchor="w")

        self.mapa = TkinterMapView(
            zona_mapa,
            width=850,
            height=780,
            corner_radius=0,
            max_zoom=19,
        )
        self.mapa.min_zoom = 12
        self.mapa.bind("<Configure>", self._limitar_zoom_minimo, add="+")
        self.mapa.pack(fill="both", expand=True)
        self.mapa.set_position(CAMPUS_LAT, CAMPUS_LON)
        self.mapa.set_zoom(16)
        self.mapa.add_left_click_map_command(self._clic_en_mapa)
        self.mapa.bind("<ButtonRelease-1>", self._comprobar_centro, add="+")
        self.iconos_tipo = {
            tipo: self._crear_icono_punto(color, 14, "#303030")
            for tipo, color in COLORES_TIPO.items()
        }
        self.icono_seleccion = self._crear_icono_punto("#00a6a6", 18, "#004c4c")
        self._agregar_marcadores()

    def _crear_icono_punto(self, color, tamano, borde):
        """Crea un punto compacto cuyo centro coincide con la coordenada del mapa."""
        icono = tk.PhotoImage(
            master=self.ventana,
            width=tamano,
            height=tamano,
        )
        centro = (tamano - 1) / 2
        radio = tamano / 2 - 1
        radio_interior = radio - 2
        for y in range(tamano):
            for x in range(tamano):
                distancia = math.hypot(x - centro, y - centro)
                if distancia <= radio:
                    pixel = color if distancia <= radio_interior else borde
                    icono.put(pixel, to=(x, y))
        return icono

    def _limitar_zoom_minimo(self, evento):
        """Mantiene el zoom mínimo después de que TkinterMapView cambia dimensiones."""
        if evento.widget is self.mapa:
            self.mapa.min_zoom = 12
            if self.mapa.zoom < self.mapa.min_zoom:
                self.mapa.set_zoom(self.mapa.min_zoom)

    def _agregar_marcadores(self):
        """Añade un marcador coloreado por cada negocio del archivo."""
        for negocio in self.negocios:
            tipo = negocio["tipo_grupo"]
            marcador = self.mapa.set_marker(
                negocio["latitud"],
                negocio["longitud"],
                icon=self.iconos_tipo[tipo],
                icon_anchor="center",
            )
            if marcador.canvas_icon is not None:
                self.mapa.canvas.tag_bind(
                    marcador.canvas_icon,
                    "<Enter>",
                    lambda evento, registro=negocio: self._mostrar_detalle_hover(
                        evento, registro
                    ),
                    add="+",
                )
                self.mapa.canvas.tag_bind(
                    marcador.canvas_icon,
                    "<Leave>",
                    self._ocultar_detalle_hover,
                    add="+",
                )

    def _mostrar_detalle_hover(self, evento, negocio):
        """Muestra los datos del punto mientras el cursor está sobre él."""
        if evento.widget is self.mapa.canvas:
            self.detalle_hover.configure(
                text=(
                    f"Tipo: {negocio['tipo_grupo']}\n"
                    f"Zona: {negocio['zona_id']}"
                ),
                fg="#222222",
            )

    def _ocultar_detalle_hover(self, evento):
        """Restaura la indicación al retirar el cursor de un marcador."""
        if evento.widget is self.mapa.canvas:
            self.detalle_hover.configure(
                text="Pasa el cursor sobre un punto para ver su información.",
                fg="#555555",
            )

    def _esta_dentro(self, latitud, longitud):
        sur, norte, oeste, este = self.limites
        return sur <= latitud <= norte and oeste <= longitud <= este

    def _clic_en_mapa(self, coordenadas):
        latitud, longitud = coordenadas
        if not self._esta_dentro(latitud, longitud):
            messagebox.showwarning(
                "Fuera del área",
                "El punto está fuera del área de datos alrededor de la UMSS.",
                parent=self.ventana,
            )
            return
        self._borrar_circulos()
        if self.marcador_elegido is not None:
            self.marcador_elegido.delete()
        self.punto_elegido = (float(latitud), float(longitud))
        self.marcador_elegido = self.mapa.set_marker(
            latitud,
            longitud,
            icon=self.icono_seleccion,
            icon_anchor="center",
        )
        self.resultado.configure(
            text=f"Punto seleccionado:\n{latitud:.6f}, {longitud:.6f}",
            fg="#222222",
        )

    def _comprobar_centro(self, evento):
        """Devuelve el mapa al campus si el arrastre supera el cuadro permitido."""
        if evento.widget is self.mapa:
            self.ventana.after(150, self._revisar_centro)

    def _revisar_centro(self):
        if self.mapa is None:
            return
        latitud, longitud = self.mapa.get_position()
        if not self._esta_dentro(latitud, longitud):
            self.mapa.set_position(CAMPUS_LAT, CAMPUS_LON)

    def _predecir(self, latitud, longitud, tipo):
        secuencia, distancia_mas_cercano = construir_secuencia(
            latitud, longitud, tipo, self.negocios, self.tipos
        )
        entrada = ((secuencia[:, : len(CARACTERISTICAS_NUMERICAS)] - self.media) / self.desviacion)
        entrada = np.concatenate(
            (entrada, secuencia[:, len(CARACTERISTICAS_NUMERICAS) :]), axis=1
        )
        probabilidad = float(
            self.modelo.predict(entrada[np.newaxis, :, :], verbose=0).ravel()[0]
        )
        return probabilidad, distancia_mas_cercano

    def evaluar(self):
        """Evalúa el punto y, si hace falta, destaca alternativas con probabilidad alta."""
        if self.punto_elegido is None:
            messagebox.showinfo(
                "Selecciona un punto",
                "Haz clic en el mapa antes de evaluar una ubicación.",
                parent=self.ventana,
            )
            return
        self._borrar_circulos()
        latitud, longitud = self.punto_elegido
        tipo = self.tipo_seleccionado.get()
        try:
            probabilidad, distancia = self._predecir(latitud, longitud, tipo)
        except (ValueError, IndexError, FloatingPointError) as error:
            messagebox.showerror(
                "No se pudo evaluar",
                f"Error al preparar la predicción: {error}",
                parent=self.ventana,
            )
            return

        advertencia = (
            "\n\nAdvertencia: Zona con pocos datos, la predicción es menos confiable."
            if distancia > 150.0
            else ""
        )
        if probabilidad >= 0.5:
            self.resultado.configure(
                text=(
                    "SÍ es buena zona para este emprendimiento\n"
                    f"Probabilidad estimada: {probabilidad:.1%}"
                    f"{advertencia}"
                ),
                fg="#16803c",
            )
            return

        lineas = [
            "NO es buena zona para este emprendimiento",
            f"Probabilidad estimada: {probabilidad:.1%}",
            "",
        ]
        alternativas = []
        for zona in self.centroides:
            try:
                prob_zona, _ = self._predecir(
                    zona["latitud"], zona["longitud"], tipo
                )
            except (ValueError, IndexError, FloatingPointError) as error:
                messagebox.showerror(
                    "No se pudo evaluar una zona",
                    f"Error al evaluar {zona['nombre']}: {error}",
                    parent=self.ventana,
                )
                return
            if prob_zona >= 0.5:
                alternativas.append((prob_zona, zona))
        alternativas.sort(key=lambda elemento: elemento[0], reverse=True)

        if alternativas:
            lineas.append("Mejores alternativas (probabilidad ≥ 50 %):")
            for prob_zona, zona in alternativas[:3]:
                lineas.append(f"• {zona['nombre']}: {prob_zona:.1%}")
                self._dibujar_circulo(zona["latitud"], zona["longitud"])
        else:
            lineas.append("Ninguna zona del dataset supera el 50 %.")
        lineas.append(advertencia)
        self.resultado.configure(text="\n".join(lineas).strip(), fg="#b3261e")

    def _dibujar_circulo(self, latitud, longitud):
        """Dibuja una zona alternativa con un polígono circular de 60 m."""
        radio = 60.0
        latitudes = []
        longitudes = []
        for angulo in np.linspace(0.0, 2.0 * math.pi, 33):
            latitudes.append(
                latitud + (radio / 111_320.0) * math.cos(float(angulo))
            )
            escala_longitud = 111_320.0 * math.cos(math.radians(latitud))
            longitudes.append(
                longitud
                + (radio / escala_longitud) * math.sin(float(angulo))
            )
        puntos = list(zip(latitudes, longitudes))
        circulo = self.mapa.set_polygon(
            puntos,
            name="Zona recomendada",
            fill_color="#ffd18a",
            outline_color="#e67e00",
            border_width=2,
        )
        self.circulos_alternativos.append(circulo)

    def _borrar_circulos(self):
        for circulo in self.circulos_alternativos:
            circulo.delete()
        self.circulos_alternativos.clear()

    def limpiar(self):
        """Retira el marcador elegido y los círculos de recomendación."""
        self._borrar_circulos()
        if self.marcador_elegido is not None:
            self.marcador_elegido.delete()
            self.marcador_elegido = None
        self.punto_elegido = None
        self.resultado.configure(
            text="Haz clic en el mapa para elegir una ubicación.",
            fg="#222222",
        )


def main():
    ventana = tk.Tk()
    try:
        Aplicacion(ventana)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        messagebox.showerror("No se pudo iniciar", str(error), parent=ventana)
        ventana.destroy()
        return
    ventana.mainloop()


if __name__ == "__main__":
    main()
