# Clasificador de Surtidores por Imagen

Este proyecto entrega un servicio **FastAPI** y una **aplicación de escritorio** que permiten identificar el tipo de surtidor a partir de una fotografía. Usa un clasificador basado en histogramas de color y un modelo _k_-NN entrenado con ejemplos etiquetados proporcionados por la empresa.

## Características

- **Entrenamiento sencillo**: Organiza tus imágenes en carpetas por tipo de surtidor y ejecuta el script de entrenamiento.
- **Predicción vía escritorio**: Clasifica imágenes desde una interfaz Tkinter sin depender de un servidor.
- **Predicción vía API**: Envía una imagen a la API y recibe el nombre del surtidor, su confianza y metadatos.
- **Catálogo consultable**: Mantén un catálogo de tipos con descripciones adicionales para entregar contexto al usuario.

## Estructura del proyecto

```
app/
  main.py              # Expone FastAPI y lanza la app de escritorio
  api/routes.py        # Endpoints de predicción y catálogo
  services/            # Núcleo del modelo y utilidades
  schemas.py           # Modelos Pydantic
  config.py            # Rutas y parámetros generales
train.py               # Script de entrenamiento
requirements.txt       # Dependencias
```

## Requisitos previos

- Python 3.10+
- Entorno virtual recomendado

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Entrenamiento del modelo

1. Crea una carpeta `dataset/` en la raíz y dentro subcarpetas por cada tipo, por ejemplo:

```
dataset/
  gilbarco_s176/
    img001.jpg
    img002.jpg
  wayne_select/
    imgA.jpg
    imgB.jpg
```

2. Actualiza `data/catalog.yaml` con la información que quieras devolver para cada tipo.
3. Ejecuta el script de entrenamiento:

```powershell
python train.py --dataset dataset --output model_artifacts
```

El proceso generará un archivo `model.joblib` y un JSON con los metadatos necesarios.

## Aplicación de escritorio

Una vez entrenado el modelo, puedes ejecutar la app de escritorio directamente:

```powershell
python app/main.py
```

La ventana te permitirá seleccionar una imagen y mostrará la predicción con confianza y metadatos.

> **Nota**: Si necesitas omitir la interfaz (por ejemplo, en pruebas automáticas), establece la variable `SURTIDOR_NO_GUI=1` antes de ejecutar el script.

### Flujo paso a paso

1. Ejecuta `python app/main.py`.
2. Haz clic en **Seleccionar imagen**.
3. Elige la fotografía del surtidor desde tu disco.
4. La aplicación mostrará la vista previa, el tipo detectado, la confianza y la descripción almacenada para ese proveedor.

#### Administrar proveedores desde la interfaz

- Pulsa **Administrar catálogo** en la barra superior.
- Selecciona un proveedor existente de la lista o crea uno nuevo con **Nuevo**.
- Ajusta el nombre visible, la descripción y las URLs de ejemplo.
- Guarda los cambios con **Guardar**: el archivo `data/catalog.yaml` se actualiza automáticamente.
- Si agregas un nuevo `label`, recuerda reentrenar el modelo para que pueda reconocerlo.

Si el modelo aún no existe, la app te avisará para que primero corras `python train.py`.

## Ejecutar la API

```powershell
uvicorn app.main:app --reload
```

### Ejemplo de solicitud

```powershell
Invoke-WebRequest -Uri "http://127.0.0.1:8000/predict" -Method POST -InFile .\foto.jpg -ContentType "image/jpeg"
```

La respuesta incluirá el tipo de surtidor y los metadatos asociados.

También puedes usar `httpx` desde Python:

```powershell
python - <<'PY'
import httpx

with open('foto.jpg', 'rb') as fh:
  files = {'file': ('foto.jpg', fh, 'image/jpeg')}
  resp = httpx.post('http://127.0.0.1:8000/predict', files=files)

print(resp.status_code)
print(resp.json())
PY
```

## Pruebas

```powershell
pytest
```

## Próximos pasos sugeridos

- Evaluar una red neuronal preentrenada (ResNet, EfficientNet) para mejorar la precisión.
- Añadir almacenamiento en la nube para el dataset y los artefactos del modelo.
- Construir un panel web que permita a usuarios subir imágenes desde el navegador.

## Registrar proveedores y descripciones

El archivo `data/catalog.yaml` define la información que se devolverá para cada tipo de surtidor. Asegúrate de que el campo `label` coincida con el nombre de la carpeta dentro de tu `dataset/`.

```yaml
- label: gilbarco_s176
  display_name: Gilbarco S-176
  description: "Surtidor doble con mangueras de alto caudal"
  examples:
    - https://tu-cdn/surtidores/gilbarco_s176_frontal.jpg
- label: wayne_select
  display_name: Wayne Select
  description: "Modelo compacto para estaciones urbanas"
```

Cuando el modelo predice un surtidor, la app de escritorio y la API incluirán `display_name`, `description` y la lista `examples` en la respuesta. Actualiza este catálogo cada vez que agregues un nuevo proveedor o quieras mejorar la descripción.

### Ejemplo de proveedor: The Coca-Cola Company

Para las pruebas iniciales incluimos un proveedor de muestra basado en The Coca-Cola Company. La entrada `cocacola` describe brevemente a la empresa y resalta algunos de sus productos más conocidos:

- La compañía se especializa en bebidas carbonatadas, energéticas y opciones sin azúcar.
- Productos emblemáticos registrados en la muestra: Coca-Cola Original, Coca-Cola Zero Sugar y variantes saborizadas como Cherry y Vanilla.
- La imagen de entrenamiento se encuentra en `dataset/cocacola/cocacola_placeholder.png` y simula un dispensador promocional.

Puedes actualizar esta información en `data/catalog.yaml` para reflejar mejor tu catálogo real o añadir nuevos productos relacionados.
