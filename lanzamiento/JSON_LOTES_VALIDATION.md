# Validación de lotes JSON — 11 de diciembre de 2026

## Pruebas locales

Ejecutadas en Python 3.12, en procesos separados para respetar los imports propios de cada servicio:

```text
python -X utf8 -m pytest lanzamiento/tests -q --tb=short
49 passed in 4.35s

python -X utf8 -m pytest lanzamiento/krea2/tests -q --tb=line --disable-warnings
179 passed in 18.63s

python -X utf8 -m pytest lanzamiento/moss/tests -q --tb=line --disable-warnings
154 passed in 15.63s

python -X utf8 -m pytest lanzamiento/qwen-image21/tests -q --tb=line --disable-warnings
153 passed in 15.43s

python -X utf8 -m compileall -q lanzamiento
# exit 0

git diff --check
# exit 0
```

Total: **535 aprobadas**. Las 49 nuevas comprueban los tres parsers, alias y sobrescrituras, JSON pegado/archivo/enlace, límites, bloqueo de redes privadas y redirecciones, conexión fijada a la IP validada, una llamada GPU por lote, persistencia antes de subir, semillas independientes, idempotencia, recuperación de subidas sin GPU, errores parciales y callbacks de entrega/repetición.

Las suites heredadas tenían 19 fallos de fixtures/expectativas: texto con mojibake, dimensiones anteriores a megapíxeles reales, rechazo de una resolución ahora válida de 4 MP, catálogo LoRA sin mock, salida ficticia FP8 sin scale/JSON ComfyUI y una entrega parcial que aún suponía el flujo anterior a álbumes. Se actualizaron esos fixtures sin desactivar validadores ni omitir pruebas. Las pruebas de entrega parcial comienzan con una imagen ya entregada; las pruebas de álbumes mantienen su cobertura separada.

## Despliegue

Desde cada carpeta se ejecutó `python -X utf8 -m modal deploy modal_app.py`:

```text
krea2-personal-v2:       App deployed in 38.859s!
moss-image-personal-v1:  App deployed in 137.280s!
qwen-image21-personal-v1: App deployed in 165.693s!
```

El preflight remoto de las tres apps confirmó archivos y perfiles disponibles, sin errores. MOSS y Qwen quedaron fijados a L4. Krea conserva su L40S existente.

## Inferencia real y R2

Por API interna CPUWriter, sin contexto de Telegram, se enviaron **dos prompts con n=2**, 256×256, un paso y CFG 1 a cada app. Es una prueba de integración y persistencia; no es una comparación de calidad ni una medición de rendimiento a resolución de producción.

| App | GPU observada | request_id | Imágenes | Misma instancia entre prompts | Manifiesto R2 |
|---|---|---|---|---|---|
| krea2-personal-v2 | NVIDIA L40S | `7b3d83d1fb02447481b5a1d02c2b63dd` | 4 | Sí | HTTP 200 |
| moss-image-personal-v1 | NVIDIA L4 | `7adc65ecd4a2454c8431afc40e7d5da1` | 4 | Sí | HTTP 200 |
| qwen-image21-personal-v1 | NVIDIA L4 | `bb7c38c84f5d45478018600bca3e04b2` | 4 | Sí | HTTP 200 |

En cada lote se comprobaron cuatro semillas distintas, `generation.lote_gpu_instance_id` idéntico entre los dos prompts, estado uploaded en cada original y HTTP 200 con status done en el manifiesto JSON de R2. Reenviar la misma solicitud con el mismo request_id devolvió exactamente el resultado guardado. MOSS también pasó `retry_lote_upload`: success true, gpu_invoked false y ninguna advertencia, conservando las imágenes y semillas.

Prefijos observados:

```text
krea2/lotes/11-12-2026_7b3d83d1fb02
moss/lotes/11-12-2026_7adc65ecd4a2
qwen21/lotes/11-12-2026_bb7c38c84f5d
```

No se enviaron mensajes de prueba al chat de Telegram. La entrega Telegram se comprobó con mocks, incluyendo álbumes existentes, entrega por prompt, repetición con semillas conservadas y nueva variante. No se hicieron mediciones comparativas de cold start o denoise: la evidencia demuestra reutilización de instancia, no un factor de aceleración.
