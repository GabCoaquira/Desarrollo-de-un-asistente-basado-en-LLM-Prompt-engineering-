\# Asistente LLM para validar historias de usuario (INVEST)



\## Instalación

```bash

pip install -r requirements.txt

```



Configura tu API key de Google AI Studio (en PowerShell):

```powershell

$env:GEMINI\_API\_KEY="tu\_api\_key\_de\_google\_ai\_studio"

```

\*(Opcional, solo si usas el proveedor `openai`):\*

```powershell

$env:OPENAI\_API\_KEY="sk-..."

```



\## Uso rápido



\### 1. Probar una sola historia con Gemini

```powershell

python invest\_assistant.py --provider gemini --model gemini-3.8-flash --story "Como docente quiero descargar la lista de asistencia en PDF para entregarla a coordinación" --ac "Dado un curso matriculado, cuando pulso Descargar PDF, entonces se descarga el archivo." --strategy few\_shot

```



\### 2. Evaluar un lote en CSV (`id, story, acceptance\_criteria, context`)

```powershell

python invest\_assistant.py --provider gemini --model gemini-3.8-flash --batch datos/historias\_ejemplo\_practicaTeoria.csv --out resultados/lote\_gemini.json

```



\### 3. Línea base heurística (sin red ni API key)

```powershell

python invest\_assistant.py --provider heuristic --story "Como usuario quiero que sea rápido"

```



\### 4. Experimento comparativo de estrategias

```powershell

python evaluate.py --data datos/historias\_ejemplo\_practicaTeoria.csv --provider gemini --model gemini-3.8-flash --strategies zero\_shot few\_shot cot --repeats 1

```



\### 5. Pruebas unitarias locales (no usan red)

```powershell

python test\_invest.py

```



\## Diseño del asistente

\- \*\*Proveedores soportados\*\*: `gemini` (SDK `google-genai`, por defecto `gemini-3.8-flash`), `openai` (`gpt-4o-mini`) y `heuristic` (reglas basadas en patrones/palabras clave, sin red).

\- \*\*Estrategias de prompting\*\*: `zero\_shot`, `few\_shot` (3 ejemplos) y `cot` (razonamiento paso a paso por criterio).

\- \*\*Salida estructurada\*\*: respuesta en JSON con puntaje `1-5`, `cumple`, `justificacion` y `sugerencia` por cada criterio (`I`, `N`, `V`, `E`, `S`, `T`), además de `historia\_mejorada`.

\- \*\*Cálculo determinista fuera del LLM\*\*: `cumple = puntaje >= 4`, puntaje global `0-100` y veredicto final (`APTA` o `REQUIERE MEJORA`) se calculan en Python.

\- \*\*Reproducibilidad y robustez\*\*: temperatura baja/fija, reintentos ante errores temporales o JSON mal formado y delimitación de entradas con etiquetas XML.





\- \*\*Conjunto de evaluación\*\*: `datos/historias\_demo.csv` es solo de prueba; para el trabajo se emplea el dataset propio (`datos/historias\_ejemplo\_practicaTeoria.csv`), cuidando que los ejemplos \*few-shot\* no se mezclen con los ítems evaluados.

