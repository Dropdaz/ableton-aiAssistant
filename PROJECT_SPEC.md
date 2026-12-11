# Proyecto: generador de música propio conectado a Ableton Live

> Documento de especificación para trabajar con Claude Code.
> Idioma de trabajo con el usuario: **español**. Código y comentarios técnicos: inglés o español, pero consistente.

---

## 0. Cómo debe trabajar Claude Code en este proyecto

**El objetivo principal del usuario es aprender** (IA, machine learning, LLMs, ingeniería), no solo obtener el resultado. Por tanto:

1. **Trabaja fase por fase.** No avances a la siguiente fase sin que la actual funcione y el usuario la haya entendido.
2. **Explica antes de escribir.** Antes de cada pieza importante (tokenización, bloque de atención, bucle de entrenamiento, sampling...) explica en pocas líneas qué hace y por qué.
3. **Escribe el modelo a mano en PyTorch.** No uses `transformers`/HuggingFace para la arquitectura principal: el valor está en implementarla. Sí se pueden usar librerías para tokenización MIDI (MidiTok) y utilidades.
4. **Código pequeño, legible y con tests mínimos.** Prefiere claridad sobre abstracción.
5. **Nunca modifiques ni sobrescribas material del usuario en Ableton** (ver sección 7).
6. **Verifica antes de afirmar.** Si una API de Ableton, una librería o un dataset no se ha comprobado, dilo y compruébalo antes de construir encima.
7. **Pide confirmación** antes de descargar datasets grandes, instalar dependencias pesadas o tocar el Remote Script instalado en Ableton.

---

## 1. Resumen del proyecto

Entrenar **desde cero un modelo de IA pequeño** que genere música simbólica (MIDI), instrumentos y automatizaciones a partir de **parámetros de control** (tonalidad, BPM, estilo, ánimo...), y que:

- **Inserte directamente el resultado en el proyecto de Ableton Live abierto** en ese momento (sin exportar/importar archivos).
- **Lea y analice el proyecto abierto** del usuario (tonalidad, acordes, densidad, dispositivos, automatización...).
- **Modifique o amplíe material existente** de forma generativa (continuar, variar, rellenar, acompañar), siempre sin destruir el original.

Solo se usan **dispositivos nativos de Ableton** (sin VST/AU de terceros).

### Lo que NO es este proyecto

- No usa un LLM (Claude u otro) en el producto final. El modelo es propio y entrenado por el usuario.
- No usa un servidor MCP (el MCP sirve para que un LLM llame herramientas; aquí no hay LLM). El puente a Ableton es directo.
- No genera audio estilo Suno. Genera **MIDI + parámetros + automatización**; el sonido lo producen los instrumentos de Ableton.
- No depende de servicios de pago. Presupuesto: ~0 €.

---

## 2. Restricciones y entorno del usuario

| Aspecto | Valor |
|---|---|
| Ableton | **Live 12.2 Suite** (confirmado por el usuario). Max for Live: **confirmado**, aparece en el navegador de Live y sus dispositivos cargan y se ejecutan |
| Sistema operativo | **Windows** (confirmado). Remote Scripts en la User Library de Ableton (típicamente `Documentos\Ableton\User Library\Remote Scripts`; verificar ruta real) |
| Hardware local | Portátil con i7 e **Intel Iris Xe** (sin CUDA) |
| Entrenamiento | **Google Colab gratuito** (GPU tipo T4, sesiones limitadas) |
| Presupuesto | Prácticamente nulo |
| Estilo musical inicial | **Techno** (confirmado). Subestilos: **hard groove, techno industrial y techno hipnótico**, más **electrónica experimental** (confirmado) |

Implicaciones:
- Local (CPU): desarrollo, depuración con mini-modelos, tokenización, inferencia de modelos pequeños, puente a Ableton, interfaz.
- Colab: solo entrenamientos reales. **Checkpoints frecuentes a Google Drive** (las sesiones se cortan).
- Tamaño de modelo objetivo: **10–30M parámetros**, contexto 512–2048 tokens, mixed precision (`torch.autocast`).

---

## 3. Arquitectura general

```
┌────────────────────┐
│  Interfaz          │  CLI → App web local → (opcional) dispositivo Max for Live
└─────────┬──────────┘
          │ HTTP local
┌─────────▼──────────┐
│  Servidor local    │  FastAPI: analizar / generar / continuar / variar / acompañar
│  (Python)          │
│  ├─ Modelo         │  Transformer decoder-only (PyTorch)
│  ├─ Tokenizador    │  MidiTok + tokens de control y de sesión
│  ├─ Decodificador  │  Tokens → eventos de sesión (determinista, sin IA)
│  └─ Analizador     │  Tonalidad, acordes, densidad... (algoritmos clásicos)
└─────────┬──────────┘
          │ socket TCP local (loopback)
┌─────────▼──────────┐
│  Remote Script     │  Python dentro de Ableton (Control Surface)
│  (dentro de Live)  │  Accede a la Live Object Model (LOM)
└─────────┬──────────┘
          │
   Proyecto de Ableton abierto
```

**Principio de diseño clave:** el modelo y la lógica viven en un servidor local; las interfaces son clientes finos e intercambiables. Cambiar de CLI a web a Max for Live no debe requerir tocar el modelo.

### Remote Script y threading

- La API de Live **solo puede usarse desde el hilo principal** de Live. El Remote Script debe recibir órdenes en un hilo aparte (servidor de sockets) y encolarlas al hilo principal (por ejemplo con `schedule_message`). Hacerlo mal produce cuelgues o fallos aleatorios.
- El Remote Script se instala en la carpeta *Remote Scripts* de la User Library de Ableton y se activa en *Options → Settings → Link, Tempo & MIDI → Control Surface* (en Live 12 "Preferences" se llama "Settings"). Depuración mediante el `Log.txt` de Ableton.
- **Referencia existente:** el proyecto open source **AbletonMCP** (https://abletonmcp.com/, licencia MIT, autor Wouter Stierhout) incluye un Remote Script con comunicación por socket de loopback y cubre sesión, pistas, clips, dispositivos y automatización. Opciones: (a) estudiarlo como referencia, (b) reutilizar su Remote Script, (c) escribir uno mínimo propio. **Antes de reutilizar, leer su código, comprobar compatibilidad con la versión de Live del usuario y respetar la licencia.** Decisión por defecto: estudiarlo y reutilizar/adaptar solo lo necesario.

---

## 4. Diseño del modelo

### 4.1 Representación

Secuencia de tokens con esta estructura:

```
[CONTROL tokens] [SESIÓN/EVENTOS tokens] [EOS]
```

**Tokens de control (condicionamiento):** tonalidad, modo, BPM (cuantizado en rangos), estilo, ánimo, instrumento, número de compases.

**Eventos (fase 2):** notas MIDI vía MidiTok (REMI o similar; evaluar BPE sobre tokens musicales para comprimir secuencias).

**Lenguaje de sesión (fases 5–7), extensión de la secuencia con eventos como:**

```
TRACK name=pad device=Wavetable
NOTE pitch=C3 pos=1.0 dur=4.0 vel=80
AUTOMATE param=Filter_Freq points=[(bar1,0.2),(bar4,0.7),(bar8,0.3)]
```

Un **decodificador determinista** (código normal) traduce esos eventos a llamadas del Remote Script.

### 4.2 Arquitectura

- Transformer **decoder-only** escrito a mano en PyTorch (embeddings, atención causal multi-cabeza, MLP, LayerNorm, residuales).
- Tamaño inicial 10–30M parámetros; escalar según resultados.
- Entrenamiento: cross-entropy next-token, AdamW, warmup + decay, mixed precision, gradient clipping, checkpoints periódicos a Drive.
- Sampling: temperatura, top-k, top-p; probar y comparar.

### 4.3 Tareas de entrenamiento para edición (fase 6)

- **Infilling:** enmascarar compases y reconstruirlos.
- **Continuación** de un clip dado.
- **Variación** de un clip.
- **Acompañamiento:** melodía → bajo / acordes / batería (pares de datos).

### 4.4 Evaluación

- Cuantitativa: loss/perplexity en validación, métricas simples (distribución de alturas, consistencia de tonalidad, repetición, densidad rítmica).
- Cualitativa: escuchar muestras en Ableton y llevar un registro de experimentos (qué se cambió y cómo sonó).
- Detectar overfitting (memorización) comparando generaciones con el dataset.

---

## 5. Datos

| Necesidad | Fuente candidata | Notas |
|---|---|---|
| Música MIDI general | Lakh MIDI, MAESTRO (piano), Nottingham (folk), otros | **Verificar licencia y condiciones de uso** de cada uno |
| MIDI con descripciones de texto (fase 8, opcional) | Datasets tipo MidiCaps | Verificar existencia, tamaño y licencia antes de usar |
| Automatización/efectos | Mensajes CC de archivos MIDI; **proyectos `.als` propios del usuario** (XML comprimido en gzip, contienen envolventes y dispositivos); datos **sintéticos** (rampas, LFO, barridos) | Es la parte más escasa y artesanal del proyecto |

Reglas:
- Guardar el dataset **ya tokenizado** (`.npy`/`.pt`) en Drive para no repetir el preprocesado.
- Separar train/validación/test **por pieza**, no por fragmento, para evitar fugas.
- Documentar origen, licencia y filtros aplicados en `data/README.md`.

---

## 6. Fases del proyecto

Cada fase termina con algo que funciona y se puede probar. No pasar a la siguiente sin cumplir los criterios de aceptación.

### Fase 1 — Datos y tokenización
**Foco:** entender los datos y qué es un token musical.
- Descargar un dataset MIDI del estilo elegido.
- Limpiar, filtrar y tokenizar con MidiTok.
- Análisis exploratorio: distribución de notas, duraciones, tonalidades, longitudes.
- Guardar dataset tokenizado.

**Aceptación:** dataset tokenizado reproducible con un script; informe breve con estadísticas; capaz de volver de tokens a MIDI y escucharlo.

### Fase 2 — Modelo con tokens de control
**Foco:** Transformers, entrenamiento, sampling.
- Implementar el Transformer a mano.
- Depurar en local con un mini-modelo y pocos datos (la loss debe bajar, debe poder sobreajustar un lote pequeño).
- Entrenar en Colab con checkpoints a Drive.
- Añadir tokens de control (tonalidad, BPM, estilo).
- Script `generate.py` que produzca `.mid`.

**Aceptación:** genera melodías de 8–16 compases en la tonalidad y estilo pedidos, medido con una métrica simple y a oído.

### Fase 3 — Puente a Ableton (escritura)
**Foco:** integración con el proyecto abierto.
- Remote Script (estudiar/adaptar AbletonMCP o escribir mínimo) con servidor de sockets y gestión correcta del hilo principal.
- Cliente Python que envíe órdenes: crear pista MIDI, crear clip, escribir notas.
- Pequeña CLI: `generate --key Am --bpm 90 --style ambient --bars 8` → aparece un clip nuevo en el set abierto.
- Cliente de pruebas por terminal para depurar sin el modelo.

**Aceptación:** una generación aparece como clip nuevo en el proyecto abierto, sin exportar archivos, y se puede deshacer.

### Fase 4 — Lectura y análisis del proyecto
**Foco:** entender el set del usuario (sin ML pesado).
- Lectura en vivo vía Remote Script: pistas, clips, notas, dispositivos, parámetros, tempo, selección actual.
- Lectura offline de `.als` (gzip + XML).
- Análisis: detección de tonalidad/escala (p. ej. perfiles de Krumhansl), acordes, densidad, rango, ritmo, resumen de dispositivos y automatización.
- Informe en texto/JSON.

**Aceptación:** `analyze` produce un informe correcto sobre un proyecto real del usuario, validado a mano.

### Fase 5 — Instrumentos y dispositivos nativos
**Foco:** diseño sonoro básico.
- Cargar dispositivos nativos por nombre (Wavetable, Operator, Drift (comprobar que existe en 12.2 Suite), Simpler, Drum Rack; efectos: Auto Filter, EQ Eight, Compressor, Reverb, Echo, Saturator, Utility).
- Herramienta que **vuelque todos los parámetros** de cada dispositivo (nombre, rango, valor por defecto, cuantizado o no) y construir con ese volcado un **diccionario de dispositivos** (alias, rangos útiles, función de cada parámetro). Documentación real de la versión del usuario.
- Extender el lenguaje de sesión con `TRACK`/`DEVICE`.

**Aceptación:** el modelo/decodificador crea una pista con el dispositivo elegido y notas dentro.

### Fase 6 — Edición generativa sobre material existente
**Foco:** condicionar el modelo con contenido del usuario.
- Entrenar con tareas de infilling, continuación, variación y acompañamiento (sección 4.3).
- Acciones del servidor: `continue`, `vary`, `fill`, `accompany`, aplicadas al clip/pista seleccionado.
- El resultado siempre va a un **clip nuevo**.

**Aceptación:** sobre un clip real del usuario, genera una continuación o variación coherente en tonalidad y ritmo.

### Fase 7 — Automatización y efectos
**Foco:** generar curvas de automatización con sentido musical.
- Datos: sintéticos + CC de MIDI + `.als` del usuario.
- Extender el lenguaje de sesión con `AUTOMATE`.
- Escritura de envolventes en clips vía API.

**Aceptación:** genera barridos de filtro/reverb/volumen coherentes con la música, escritos como automatización real en el clip.

### Fase 8 — Interfaz y lenguaje
**Foco:** experiencia de uso.
- **8a. CLI** completa (ya existe desde la fase 3).
- **8b. App web local** (FastAPI + frontend simple): selectores de control, botones de acción, informe del proyecto, lectura de la selección actual de Ableton.
- **8c. Comandos con gramática** (`transpose track 2 +3`, `filter track 1 = 0.4`) para ediciones deterministas.
- **8d. Palabras clave → etiquetas** con reglas ("oscuro", "lento", "en la menor").
- **8e. (Opcional) Codificador de texto pequeño** preentrenado y congelado (tipo MiniLM, ~22M) para condicionar con frases; o clasificador de intenciones pequeño.
- **8f. (Opcional) Dispositivo Max for Live** (el usuario tiene Suite) como capa fina que llame al servidor local.

**Aceptación:** el usuario puede trabajar con el flujo completo desde la web sin tocar la terminal.

---

## 7. Seguridad de los proyectos de Ableton

- **Nunca sobrescribir ni borrar** material existente. Toda salida va a pistas/clips **nuevos**, o a un duplicado del clip original.
- Recomendar **guardar el set antes** de cualquier prueba; probar con proyectos de usar y tirar.
- Validar parámetros (rangos, ids existentes) antes de llamar a la API; errores claros, no excepciones opacas.
- Operaciones deshacibles siempre que sea posible (Ctrl+Z en Live).
- Un modo `--dry-run` que muestre qué se haría sin tocar el proyecto.

---

## 8. Estructura de repositorio propuesta

```
music-ai/
├── README.md
├── PROJECT_SPEC.md          # este documento
├── pyproject.toml
├── data/
│   ├── README.md            # orígenes, licencias, filtros
│   ├── download.py
│   ├── tokenize_midi.py     # no "tokenize.py": choca con el módulo estándar
│   └── explore.ipynb
├── model/
│   ├── transformer.py       # arquitectura a mano
│   ├── dataset.py
│   └── sampling.py
├── train.py                 # bucle de entrenamiento con checkpoints
├── generate.py              # tokens → .mid
├── session/
│   ├── language.py          # definición del lenguaje de sesión
│   └── decoder.py           # eventos → órdenes de Ableton
├── analysis/
│   ├── key_detection.py
│   ├── chords.py
│   └── als_parser.py
├── ableton/
│   ├── remote_script/       # corre dentro de Live
│   ├── client.py            # cliente de sockets
│   └── dev_console.py       # cliente de pruebas por terminal
├── server/
│   └── app.py               # FastAPI
├── ui/
│   └── web/                 # fase 8b
├── notebooks/
│   └── colab_train.ipynb    # solo lanzador: clona el repo y ejecuta train.py
├── tests/
└── experiments/
    └── LOG.md               # registro de experimentos
```

Convenciones:
- El código vive en Git; el notebook de Colab solo **clona el repo y lanza** `train.py`.
- Cada experimento se anota en `experiments/LOG.md` (configuración, loss, impresión al escuchar).

---

## 9. Riesgos y mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Hilo principal de Live mal gestionado | Cuelgues/fallos aleatorios | Cola + `schedule_message`; cliente de pruebas; estudiar AbletonMCP |
| Parámetros de dispositivos con nombres técnicos | El modelo/decodificador no sabe qué mover | Volcado automático + diccionario curado (fase 5) |
| Pocos datos de automatización | Fase 7 débil | Datos sintéticos + CC + `.als` propios; empezar por casos simples |
| Colab corta sesiones | Pérdida de entrenamiento | Checkpoints cada pocos minutos, reanudación |
| Deriva a largo plazo en generación | Música incoherente | Contexto más largo, mejor tokenización, generación por secciones |
| Daño a proyectos reales | Pérdida de trabajo | Sección 7 |
| Compatibilidad entre versiones de Live | El script no funciona | Confirmar versión del usuario; probar en un set vacío primero |
| Licencias de datasets | Problemas legales | Documentar y verificar cada dataset |
| Scope creep | Proyecto nunca terminado | Respetar criterios de aceptación; cada fase entrega algo usable |

---

## 10. Decisiones pendientes (preguntar al usuario antes de la fase indicada)

1. ~~Estilo musical inicial~~ → **resuelto: techno**, subestilos **hard groove, industrial e hipnótico**, más **electrónica experimental**. Pendiente: confirmar con qué **pista única** se empieza antes de pasar a multipista. Recomendación: empezar por **patrones de batería (kick, hi-hat, percusión)**, que son el núcleo de los tres subestilos de techno, y añadir la **línea de bajo** después.

> **Implicaciones de los subestilos elegidos:**
> - **Hard groove:** muy percusivo (congas, bongos, claps, rides), patrones en bucle con *swing* y ghost notes, ~135–145 BPM. Conviene conservar la **micro-temporización y la velocidad** (no cuantizar del todo) porque el groove está ahí.
> - **Industrial:** bombos distorsionados, ruido y texturas metálicas, ~130–150 BPM. Gran parte del carácter es **timbre** (Saturator, Auto Filter, Reverb): pesa más en las fases 5 y 7 que en las notas.
> - **Hipnótico:** bucles muy repetitivos con evolución lenta y sutil, ~125–135 BPM. Ideal para un modelo pequeño; el interés está en la **variación mínima a lo largo de muchos compases** y en la automatización.
> - **Electrónica experimental:** ritmos irregulares, compases no 4/4, poca rejilla. Es la más difícil de modelar y de encontrar en MIDI: **dejarla para después** de que el modelo funcione con techno, o tratarla como un token de estilo con pocos datos.
> - Rango de BPM del token de control: ~120–150 cubre los tres subestilos de techno; el experimental puede necesitar rangos aparte.

> **Implicaciones específicas del techno (tener en cuenta en las fases 1–2 y 7):**
> - Tempo típico estrecho (aprox. 120–150 BPM, según subestilo): el token de BPM puede tener pocos rangos y la rejilla rítmica es muy regular (principalmente 16avos, compás 4/4).
> - La **batería y el ritmo** son el núcleo: bombo a cuatro tiempos, hi-hats, percusión. Los patrones son cortos (1–4 compases) y se repiten, así que los modelos pequeños los aprenden bien.
> - El **bajo** suele ser una línea repetitiva de pocas notas y la melodía armónica es mínima, lo que reduce la complejidad de la tokenización.
> - Gran parte del interés musical está en la **evolución del timbre y la automatización** (filtros, resonancia, reverb, delays, volumen por sección), que encaja directamente con la fase 7.
> - Los datasets MIDI de techno son escasos y de calidad irregular (muchos son loops sueltos o transcripciones). Hay que **buscar fuentes con género** o curar manualmente un subconjunto, verificando licencias; no asumir que existe un dataset grande y limpio. Plantear también **datos sintéticos** (generar patrones con reglas y variaciones) como complemento válido.
> - Para estructura, considerar tokens de sección típicos del techno (intro, build-up, drop, breakdown, outro) en fases posteriores.

> **Implicaciones de elegir electrónica (tener en cuenta en las fases 1–2):**
> - La electrónica es **multipista por naturaleza** (batería, bajo, acordes, lead). Eso exige tokenización multipista (comprobar qué esquemas ofrece MidiTok para ello) y secuencias más largas que una melodía de piano.
> - Gran parte de su carácter está en la **batería y el ritmo** (percusión en el canal 10 de MIDI, patrones repetitivos) y en el **diseño sonoro/automatización**, que es justo lo que busca el proyecto.
> - Los datasets MIDI de electrónica suelen ser **menos limpios** que los de piano o clásica, y los grandes (p. ej. Lakh MIDI) **no traen etiquetas de género fiables**: habrá que filtrar, etiquetar o usar fuentes con género (verificar disponibilidad y licencia). Es probable que haga falta curar un subconjunto.
> - Ventaja: la música electrónica es muy **repetitiva y estructurada en bucles**, lo que facilita que un modelo pequeño produzca resultados coherentes.
2. ~~Versión de Live y sistema operativo~~ → **resuelto: Live 12.2 Suite en Windows.** Max for Live también confirmado. Pendiente solo: comprobar qué dispositivos nativos incluye esta versión.
3. **Reutilizar el Remote Script de AbletonMCP o escribir uno propio mínimo** → antes de la fase 3. Nota: la web de AbletonMCP indica que está validado en Live 12.4.16 y que soporta Live 11 y 12; **comprobar en 12.2** (algunas funciones, como el soporte de VST/AU, son de 12.3/12.4 y no afectan a este proyecto, que usa solo dispositivos nativos).
4. **Vocabulario de tokens de control** (qué estilos y ánimos) → durante la fase 2.
5. **Qué dispositivos nativos priorizar** según la edición/versión instalada → antes de la fase 5.

---

## 11. Primer paso concreto

Fase 1, sin GPU y sin tocar Ableton:
1. Acotar con el usuario el subestilo de techno y empezar por una sola pista (patrón de batería o línea de bajo).
2. Crear el repositorio con la estructura de la sección 8.
3. Elegir y descargar un dataset MIDI (verificando licencia).
4. Tokenizar con MidiTok y hacer el análisis exploratorio.
5. Comprobar el viaje de ida y vuelta: MIDI → tokens → MIDI, y escucharlo.
