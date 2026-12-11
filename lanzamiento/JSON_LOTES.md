# Lotes JSON: Krea 2, MOSS y Qwen Image 2.1

En el bot del modelo, pegá el JSON (también dentro de un bloque ```json), adjuntá un archivo `.json`, o enviá `/lote https://servidor-publico/lote.json`. Un enlace solo también funciona. `/lotes` muestra la ayuda. Se muestra una confirmación antes de generar, igual que en los prompts habituales.

```json
{
  "prompts": [
    {"id": "retrato", "prompt": "portrait in soft daylight", "size": "3:4", "n": 6},
    {"id": "paisaje", "prompt": "mountains at sunrise", "size": "16:9", "n": 8}
  ],
  "configs": {
    "model": "mi_alias_de_modelo",
    "steps": 20,
    "cfg": 3.5
  },
  "loras": {"mi_alias_de_lora": 0.2}
}
```

Reemplazá los alias por los de la Biblioteca del bot correspondiente. `model` y `loras` se pueden omitir para usar el perfil actual sin LoRAs. Cada bot consulta sus propios alias; no comparte alias con los otros modelos. Los valores del ejemplo no activan aceleradores ni adaptadores turbo.

`configs` aporta valores comunes. Cada entrada puede sobrescribirlos directamente o mediante su propio objeto `configs`. Las LoRAs por prompt se mezclan con las comunes; peso 0 desactiva una LoRA común. Los prompts también pueden ser strings. `id` es opcional, único, con letras/números/guiones, hasta 64 caracteres.

Se admiten `size` (proporción), `mp` (0.25–4; por defecto 1.5 MP), `width`/`height`, `n`, `steps`, `cfg`, `negative_prompt`, `seed`, `seeds` y los parámetros del contrato de cada modelo. Se aceptan `hight`/`wight` como compatibilidad. El texto puede usar las opciones habituales de Telegram; evitá repetir en el texto una opción declarada también en JSON. MOSS conserva sus prompts de layout JSON nativos: un objeto sin `prompts` sigue siendo un prompt normal.

Límites: 256 KiB por documento, 1–20 prompts, 1–8 imágenes por prompt y 64 imágenes en total. El checkpoint, encoder, VAE y precisión deben ser iguales en todo el lote; las dimensiones, pasos, CFG y LoRAs pueden cambiar. Todos los archivos y parámetros se validan antes de invocar GPU. Para cambiar de checkpoint, enviá otro lote. Los enlaces deben descargar JSON UTF-8 directamente desde un servidor público HTTP/HTTPS en puerto 80/443; se validan también las redirecciones.

## Semillas y resultados

Al omitir `seed` y `seeds`, cada imagen recibe una semilla aleatoria independiente y única en el lote. La fecha y el identificador del lote no intervienen en el sorteo. Una `seed` explícita fija la primera imagen de ese prompt; `seeds` permite fijar sus n imágenes. Las semillas elegidas quedan guardadas antes de iniciar GPU y se conservan durante la recuperación. Repetir lote conserva las semillas; Nuevas semillas vuelve a sortearlas.

Telegram entrega los resultados por prompt, con el identificador y su posición dentro del lote. Las tandas usan álbumes y miniaturas existentes; los originales PNG y metadatos quedan en Volume/R2. El resumen final permite repetir el lote o crear nuevas semillas. Una entrega incierta requiere revisar el chat y reenviar explícitamente; no repite inferencia.

```text
moss/lotes/11-12-2026_abc123def456/
  manifest.json
  <original>.png
  <original>.png.json
  previews/<miniatura>.jpg
  previews/<miniatura>.jpg.json
```

Los otros bots usan `krea2/lotes/...` y `qwen21/lotes/...`, respetando sus prefijos habituales. La fecha corresponde a Buenos Aires al aceptar el lote. `manifest.json` contiene prompts, configuraciones efectivas, modelos/LoRAs resueltos, semillas y resultados por imagen. Se actualiza después de cada prompt y al finalizar. Cada imagen conserva también sus metadatos habituales.

## API y recuperación

Las tres APIs ofrecen `POST /lotes`, con la misma autenticación Bearer existente. Enviá el documento directamente o `{"url":"https://servidor-publico/lote.json"}`. Para un archivo local, enviá su contenido como cuerpo HTTP JSON. También se admite `POST /jobs` con `operation: "lote"`.

La respuesta es HTTP 202 con `call_id`, `request_id` y rutas de consulta. Consultá `GET /jobs/{call_id}` para el resultado y `GET /records/{request_id}/progress` para el progreso. Usá `Idempotency-Key` para recuperar la misma solicitud sin repetir GPU. Las semillas, archivos elegidos y el identificador de la llamada GPU quedan en el registro durable. Un envío incierto entre spawn y commit se bloquea para evitar duplicar inferencia. Una falla de un prompt deja disponibles los anteriores y el resultado marca el lote parcial.

Para reintentar solamente subidas de originales/miniaturas/manifiesto, enviá `POST /lotes/retry-upload` con `{"job_id":"<request_id de 32 caracteres>"}`. Esta operación usa los archivos guardados y nunca llama a GPU ni envía mensajes a Telegram. Una subida fallida conserva una advertencia y la copia de Volume.

## Ejecución

Una llamada GPU procesa todos los prompts en el mismo Engine. Cada prompt usa el batch n existente. Una CPU independiente guarda y confirma los originales antes de que la GPU avance; luego sube R2 y entrega Telegram mientras la GPU calcula el siguiente prompt. Los modelos se mantienen cargados entre prompts. Los metadatos `generation.lote_gpu_instance_id` permiten comprobar que compartieron la misma ejecución.

Esta mejora amortiza el arranque y la carga entre prompts. El coste de denoise depende de los pasos y dimensiones elegidos; esta función no reduce automáticamente los pasos ni cambia el modelo.
