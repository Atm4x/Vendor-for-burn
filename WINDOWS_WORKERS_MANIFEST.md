# Манифест нативных воркеров NeuroMita для Windows x64

Каждый воркер — отдельный Rust-процесс. NeuroMita устанавливает пакет и веса, запускает EXE с выбранным бэкендом, передаёт запросы по stdin/stdout и управляет процессом. Для установки по готовому плану и инференса пользователю достаточно нативного воркера и зависимостей выбранного бэкенда. Python используется только при подготовке плана через `create_install_plan.py`, если для выбранной RAG-модели нужен свой план.

## Установка Windows-пакета

EXE собираются на Rust **1.100.0** и публикуются в одном релизе. Интеграция обращается к фиксированному тегу `native-workers-v1.0.0` и читает индекс актуальных пакетов. [Релиз](https://github.com/Atm4x/Vendor-for-burn/releases/tag/native-workers-v1.0.0) · [Индекс ZIP](https://github.com/Atm4x/Vendor-for-burn/releases/download/native-workers-v1.0.0/staged-release-index.json)

1. **Проверить индекс.** В текущей схеме `2` у каждой записи `packages[]` есть `package_id`, `package_version`, `source_revision`, `path`, `size_bytes` и `sha256`. У старой схемы `1` версия и ревизия общие. Происхождение индекса можно сверить командой `gh attestation verify staged-release-index.json --repo Atm4x/Vendor-for-burn`.
2. **Выбрать ZIP по `package_id`.** Скачать `https://github.com/Atm4x/Vendor-for-burn/releases/download/native-workers-v1.0.0/<path>`, где `path` взят буквально из записи. Сверить размер и SHA-256. При повторной сборке той же версии имя может получить суффикс хеша. Идентичность установки закрепляется по версии, `source_revision` и SHA-256 ZIP. Использовать `model_id` для выбора модели уже внутри пакета.
3. **Проверить содержимое.** Распаковать ZIP в staging-каталог, проверив, что пути записей остаются внутри него. Прочитать `worker-package.json` или `worker-manifest.json` у RVC. Сверить ID, версию, ревизию, `os=windows`, `arch=x86_64`, `worker_protocol=1`, а также размер и SHA-256 файла из `executable` и заявленных `runtime_files`. Сохранять пути из манифеста. У Beat This! EXE лежит в `model/`, SoXR — в `runtime/soxr/0.1.3/soxr.dll`.
4. **Подготовить модель.** Скачать или выбрать локальные артефакты, проверить их и сохранить сопоставление CLI-аргументов с абсолютными путями. Пакет воркера и набор весов можно устанавливать и обновлять отдельно. В GUI готовность модели появляется после успешного `load` и `warmup`.

Пуш в `main` запускает CI для пакетов с изменённым `models/<модель>/worker-version.txt`. Ручной запуск принимает ID пакета и опциональную версию. CI обновляет подписанный индекс релиза. Заменённые ZIP удаляются после публикации нового индекса. Подтверждённый план установки держит конкретную запись индекса. Если её ZIP исчез при обновлении релиза, нужно обновить план и снова подтвердить выбранную ревизию. [Windows workflow](.github/workflows/build-native-workers-windows.yml)

## Установка весов по install plan

У OmniVoice, Whisper и Semantic путь к готовому плану записан в поле `install_plan` манифеста ZIP. Поле `schema_version` плана сейчас равно `1`. Выбрать запись `models[]` по `model_id` и `service`, сохранить её `source_revision` и `launch_arguments`. Ревизия плана относится к upstream весов. Ревизия из индекса релиза относится к исходникам EXE. [План OmniVoice](models/omnivoice/install-plan.json) · [План Whisper](models/whisper/install-plan.json) · [План Semantic](models/semantic/install-plan.json)

1. Пройти все записи `downloads[]`. `role` описывает назначение файла, `argument` задаёт его CLI-флаг, `path` задаёт относительный путь внутри каталога этой модели и ревизии. Для каждой загрузки сохранить `url`, `size_bytes` и `sha256` как часть подтверждённого плана.
2. Скачать файлы во временный каталог и сверить размер и SHA-256. Для уже имеющегося файла, выбранного для этой записи, применить те же проверки. Сохранять вложенность из `path`. Например, у OmniVoice файлы `model.safetensors` и `audio_tokenizer/model.safetensors` выполняют разные роли.
3. Опубликовать проверенный набор файлов и добавить на запуск пару `argument`, `абсолютный_путь` для каждой записи. Добавить `launch_arguments` выбранной модели один раз. В Semantic там могут быть `--task`, параметры pooling и префиксы. Проверить, что итоговые аргументы покрывают обязательные роли из манифеста ZIP.

Например, у `whisper_large_v3_turbo` план выбирает `--model-id whisper_large_v3_turbo` и три загрузки. `model.safetensors` передаётся через `--checkpoint`, `tokenizer.json` через `--tokenizer`, `generation_config.json` через `--generation-config`. Бэкенд, DLL и каталог обмена добавляет хост. Другой вариант Whisper использует свой набор файлов с теми же именами.

| Пакет | Откуда взять артефакты |
| --- | --- |
| **OmniVoice, Whisper, Semantic** | Готовый `install-plan.json` внутри ZIP. Для другой совместимой HF-модели Semantic хост может принять отдельно подготовленный план или явный набор локальных файлов. [Генератор плана](models/semantic/create_install_plan.py) |
| **Beat This!** | `models[].weights` в манифесте ZIP содержит `url`, `argument` и объект `file` с путём, размером и SHA-256. У каждой модели свои веса. SoXR уже в ZIP. |
| **Silero** | `models[].checkpoint` в манифесте ZIP содержит URL, размер и SHA-256. Аргумент `--checkpoint` получает путь к выбранному совместимому `.pt`. |
| **GigaAM** | `models[].external_files` задаёт роли, имена и аргументы. Для автоматической загрузки хосту нужен план с URL, размерами и SHA-256. Можно выбрать локальный checkpoint и нужные токенизаторы. |
| **RVC** | Хост выбирает файлы `voice`, `hubert`, `rmvpe` и при необходимости FAISS `index`. Голос и индекс можно сменить через IPC после запуска. [Контракт RVC](models/tts-with-rvc-rs/IPC_STDIO_WORKER.md) |
| **F5-TTS и Fish Speech** | Манифест ZIP задаёт `artifact_arguments`. Хост подаёт уже подготовленные локальные файлы или скачивает их по своему плану. Для F5-TTS сверить RU/cross-lingual и наличие speed-весов для cross-lingual. Для Fish Speech нужны комплекты semantic и Firefly. |

Для отдельного плана используйте доверенный источник и закрепите его содержимое при подтверждении установки. Для пользовательского локального набора запишите фактические пути и SHA-256. Совместимость архитектуры проверяется при `load`, доступность бэкенда и выполнение графа — при `warmup` и пробном инференсе.

## Пакеты и запуск

Первый аргумент EXE — `--ipc-stdio`. Бэкенд выбирается через `--backend`. Один процесс держит выбранную модель и бэкенд. Перед запуском хост создаёт каталоги обмена, разрешает артефакты в абсолютные пути и передаёт каждый аргумент отдельно через API запуска процесса. Варианты исполнения берутся из `backends`, `execution_variants` или `execution_variant` манифеста пакета. Для Semantic дополнительно учитывается архитектура выбранной модели. Если отдельного плана нет, фиксированные модельные аргументы берутся из `models[].launch_arguments` или `models[].arguments` у Beat This! и GigaAM.

| Пакет и EXE | Бэкенды Windows-пакета | Аргументы запуска |
| --- | --- | --- |
| **beat-this** · **model/beat-this-rs.exe** | **cpu** (Burn Flex) | **--model-id** с **beat_this_small1** или **beat_this_final1**, **--checkpoint**, **--runtime-dir**, **--input-dir**. |
| **gigaam-v3** · **gigaam-rs.exe** | **cpu**, **cuda**, **wgpu** | **--model-id**, **--checkpoint**, **--input-dir**. Для отдельных моделей **--config**, **--tokenizer** или пара **--raw-tokenizer** и **--e2e-tokenizer**. Для SSL нужен **--output-dir**. |
| **rvc-v2** · **rvc-worker.exe** | **cpu**, **cuda**, **wgpu** | **--voice**, **--hubert**, **--rmvpe**, **--input-dir**, **--output-dir**. Опциональны **--index**, **--gpu-id**, **--batch-size**. |
| **silero-tts** · **silero-tts.exe** | **flex** (Burn Flex) | **--checkpoint**, **--input-dir**, **--output-dir**. Архитектуру и список голосов определяет checkpoint. Отдельные сборки с GPU-фичами могут предоставлять **cuda** и **wgpu**. |
| **f5-tts** · **f5-tts-worker.exe** | **cuda**, **wgpu**, **trt** | **--model-id** с **f5_tts_ru** или **f5_tts_cross_lingual**, **--dit-weights**, **--vocos-weights**, **--vocab**, **--input-dir**, **--output-dir**. Для cross-lingual нужен **--speed-weights**. **--gpu-id** опционален на всех трёх бэкендах. |
| **fish-speech-1.5** · **fish-speech-worker.exe** | **cuda**, **wgpu**, **trt** | **--semantic-config**, **--semantic-tokenizer**, **--semantic-manifest**, **--semantic-weights**, **--firefly-config**, **--firefly-manifest**, **--firefly-weights**, **--input-dir**, **--output-dir**. Опциональны **--seed** и один из **--gpu-id**, **--gpu-index**. |
| **omnivoice** · **omnivoice-worker.exe** | **cpu**, **cuda**, **wgpu** | **--model-id omnivoice**, **--checkpoint**, **--config**, **--tokenizer**, **--codec-checkpoint**, **--codec-config**, **--input-dir**, **--output-dir**. |
| **whisper** · **whisper-worker.exe** | **cpu**, **cuda**, **wgpu** | **--model-id** с **whisper_large_v3_turbo** или **whisper_large_v3**, **--checkpoint**, **--tokenizer**, **--generation-config**, **--input-dir**. |
| **semantic** · **semantic-worker.exe** | Qwen3 на **cpu**, **cuda**, **wgpu**. BERT, DistilBERT, RoBERTa и XLM-R на **cpu** через Candle. | **--task embedding** либо **--task reranker**, **--model-id**, **--checkpoint**, **--config**, **--tokenizer**. Опции pooling, префиксов и классификации задаются для конкретной модели. |

Пакет **gigaam-v3** также декларирует варианты V4 и multilingual. Для обычного пакета точные ID и роли артефактов берутся из записи модели в манифесте. Для пользовательской модели Semantic ID и роли задаёт её план. Произвольный путь к checkpoint поддерживается в пределах совместимых форматов и архитектур.

## Транспорт и жизненный цикл

- Один объект UTF-8 JSON на строку с завершающим LF. Запрос содержит **version: 1**, UUID **id**, **command** и объект **payload**. stdout передаёт ответы IPC, stderr — диагностику. Рабочий предел входного кадра — 1 МиБ. Размер допустимого кадра ответа хост учитывает отдельно, особенно для батчей эмбеддингов.
- Ответ содержит те же **version** и **id**, флаг **ok**, **result** и **error**. Успешный ответ имеет **error: null**. Ошибка команды имеет **ok: false**, **result: null** и текстовое **error**. Хост проверяет версию и UUID. При битом кадре, EOF или аварии хост пересоздаёт процесс при необходимости.
- Штатная последовательность — `capabilities → load → warmup → status → infer`. Адаптер проверяет версию контракта сервиса и согласует `backend` или `backends` в `capabilities` с параметрами запуска. Готовность подтверждает `status.result.phase == "ready"`. `infer` можно повторять в том же процессе. `unload` освобождает модель, `shutdown` отвечает и завершает процесс.
- **Load** получает **{"model_id":"…"}** у Beat This!, GigaAM, OmniVoice, Whisper и Semantic. У RVC, Silero, F5-TTS и Fish Speech payload равен **{}**. **Capabilities**, **warmup**, **status**, **unload** и **shutdown** получают **{}**. Beat This!, GigaAM, RVC, OmniVoice, Whisper и Semantic отвечают полями **loaded** и **warm**. F5-TTS и Fish Speech возвращают пустой **result**, Silero возвращает текущий статус. Универсальная проверка готовности использует **ok** и фазу **ready**.
- Хост читает stderr отдельно от ответов, ждёт ответ с нужным `id` перед отправкой следующей команды и задаёт отдельные таймауты загрузки, прогрева, инференса и завершения. При аварии или истечении таймаута хост завершает процесс и при необходимости создаёт новый. Смена бэкенда, GPU или набора DLL требует нового процесса. RVC поддерживает смену голоса внутри процесса. У TTS с клонированием голоса референс передаётся в `infer`. У Silero голос выбирается полем `speaker` в запросе.

Запросы загрузки и проверки готовности Whisper в JSONL.

~~~json
{"version":1,"id":"8395a542-8075-494e-b228-afc37dcf1f96","command":"capabilities","payload":{}}
{"version":1,"id":"25e4c65f-c4b2-4e70-b203-158f051fd341","command":"load","payload":{"model_id":"whisper_large_v3_turbo"}}
{"version":1,"id":"354da897-b671-405d-8c81-5a79236d471e","command":"warmup","payload":{}}
{"version":1,"id":"074422ac-2af6-47d0-bb3a-6a41a9ccbdc0","command":"status","payload":{}}
~~~

~~~json
{"version":1,"id":"074422ac-2af6-47d0-bb3a-6a41a9ccbdc0","ok":true,"result":{"phase":"ready","model_id":"whisper_large_v3_turbo","backend":"cuda"},"error":null}
~~~

### Файлы обмена

Дескриптор снимка содержит **file_name**, **size_bytes**, **sha256**. **File_name** — одно имя файла ASCII внутри каталога обмена, например **utterance-3.wav**. Хост полностью записывает файл перед запросом. Воркер проверяет путь, длину, хеш и формат. Предельный размер входного снимка обычно 64 МиБ. Ограничения длительности и форматов задаёт конкретный сервис. Хост так же проверяет выходной файл по дескриптору и удаляет снимки после использования.

### Полезная нагрузка по сервисам

- **Beat This!** Поля **beats_version: 1**, **kind: "beats"**, **input** со снимком WAV или FLAC. Ответ содержит **beats_seconds** и **downbeats_seconds**. [Исходник IPC](models/beat_this/src/worker.rs)
- **GigaAM.** Поля **gigaam_version: 1**, **kind: "asr"**, **input**. **Word_timestamps**, **segments**, **language** и **head** зависят от checkpoint. Ответ ASR содержит **text** и **segments**. Для соответствующих моделей доступны **emotion** и **embeddings**. SSL возвращает **frames**, **channels** и дескриптор файла float32 little-endian. Совместимые Zapformer дополнительно предоставляют **stream_start**, **stream_push**, **stream_finish**, **stream_cancel**. Хост управляет границами речи и порядком PCM-пакетов. [Контракт GigaAM](models/gigaam/IPC_STDIO_WORKER.md)
- **RVC.** Поле **input** со снимком WAV. Опции **index_rate**, **pitch_shift_semitones**, **rms_mix_rate**. Результат — WAV в **output**. Команда **set_voice** принимает абсолютный **voice** и опциональный **index**. Пропуск **index** отключает поиск по FAISS. После успешной смены требуется **warmup**. При сбое смены остаётся предыдущий голос. HuBERT, RMVPE, GPU и комплект библиотек остаются в процессе. [Контракт RVC](models/tts-with-rvc-rs/IPC_STDIO_WORKER.md)
- **Silero.** Поля **silero_version: 1**, **input** с видом входа и текстом, **speaker**, **sample_rate**. Список голосов, частот и типов ввода определяется **status** после загрузки. Результат — PCM16 WAV в **audio**. [Контракт Silero](models/silero-tts/IPC_STDIO_WORKER.md)
- **F5-TTS.** Поля **tts_version: 1**, **text**, **reference** со снимком WAV, **seed**, **steps** от 2 до 128. Для русской модели нужен **reference_text**, для cross-lingual он опционален. Результат — 24 кГц PCM16 WAV в **output**. [Исходник IPC](models/f5_tts/src/bin/f5-tts-worker.rs)
- **Fish Speech 1.5.** Поля **tts_version: 1**, **text**, **reference**, **reference_text**, **max_new_tokens** от 1 до 2048. **Seed** привязан к запуску. Установщик подаёт подготовленные веса и конфигурации semantic/Firefly с их манифестами. Результат — WAV в **output**. [Исходник IPC](models/fish-speech/src/bin/fish-speech-worker.rs)
- **OmniVoice.** Поля **tts_version: 1**, **text**, **reference**, **reference_text**, **steps** от 1 до 64, **seed**, опциональный **language**. Результат — 24 кГц PCM16 WAV в **output**. [Контракт OmniVoice](models/omnivoice/IPC_STDIO_WORKER.md)
- **Whisper.** Поля **asr_version: 1**, **input** со снимком WAV, опциональный **language** с кодом языка или **auto**. Ответ содержит текст, длительность и частоту обработки 16 кГц. Декодирование greedy. [Контракт Whisper](models/whisper/IPC_STDIO_WORKER.md)
- **RAG.** Для эмбеддингов подаются **texts** и **purpose** (**query** или **document**). Ответ содержит **dimensions** и L2-нормализованные **vectors** в исходном порядке. Для реранкинга подаются **query** и **candidates**, возвращаются **scores** в порядке кандидатов. До 32 элементов на запрос. Архитектура выбирается из **config.json**, веса читаются из одного Safetensors. Pooling задаётся через **--pooling-config** или **--pooling cls|mean|last**. Qwen3 использует last-token pooling. При смене модели, pooling или префиксов нужно пересчитать индекс эмбеддингов. [Контракт RAG](models/semantic/IPC_STDIO_WORKER.md)

## Внешний бэкенд и DLL

| Аргумент | Поведение |
| --- | --- |
| **--backend-path <абсолютный путь>** | Существующий каталог регистрируется в Windows DLL search path текущего процесса. Существующий файл DLL загружается так же, как при **--runtime-dll**. |
| **--runtime-dll <абсолютный путь к DLL>** | Повторяемый аргумент. Воркер загружает перечисленные файлы до инициализации GPU, сверяет фактические пути модулей и отклоняет конфликт с одноимённой загруженной DLL из другого каталога. |
| **--backend cuda**, **--backend wgpu** или **--backend trt** | Выбирает скомпилированный бэкенд. CPU/Flex отклоняет параметры GPU-библиотек. Выбор DLL действует внутри указанного бэкенда. |

Опубликованные GPU-пакеты объявляют `native_runtime.backends`, `native_runtime.backend_path` и `native_runtime.runtime_dll`. Применять эти параметры к бэкендам, перечисленным в этом поле. Для Beat This! `--runtime-dir` указывает на `<распакованный ZIP>/runtime`. У GigaAM этот флаг допустим для совместимости запуска. Для каталога GPU-библиотек используется `--backend-path`.

Пример запуска Whisper из готового плана. `$packageRoot` указывает на проверенный распакованный ZIP. `$modelRoot` содержит проверенные загрузки выбранной ревизии. После запуска воркер ждёт JSONL-команды из раздела про IPC.

~~~powershell
$packageRoot = 'D:\Workers\whisper'
$modelRoot = 'D:\Models\Whisper\41f01f3fe87f28c78e2fbf8b568835947dd65ed9'
$inputDir = 'D:\WorkerData\Whisper\Input'
$package = Get-Content -LiteralPath (Join-Path $packageRoot 'worker-package.json') -Raw | ConvertFrom-Json
$plan = Get-Content -LiteralPath (Join-Path $packageRoot $package.install_plan) -Raw | ConvertFrom-Json
$model = @($plan.models | Where-Object model_id -CEQ 'whisper_large_v3_turbo')
if ($model.Count -ne 1) { throw 'Whisper Turbo missing from install plan' }
New-Item -ItemType Directory -Path $inputDir -Force | Out-Null

$workerArgs = @(
  '--ipc-stdio', '--backend', 'cuda',
  '--backend-path', 'D:\CUDA\v12.8\bin',
  '--runtime-dll', 'D:\CUDA\v12.8\bin\nvrtc64_120_0.dll',
  '--runtime-dll', 'D:\CUDA\v12.8\bin\cudart64_12.dll',
  '--input-dir', $inputDir
) + @($model[0].launch_arguments)
foreach ($download in $model[0].downloads) {
  $workerArgs += @($download.argument, (Join-Path $modelRoot $download.path))
}
$worker = Join-Path $packageRoot $package.executable.path
& $worker @workerArgs
~~~

- **NVRTC** компилирует CUDA-ядра во время работы. В CUDA 12.x DLL обычно называется **nvrtc64_120_0.dll**. CUDA 12.8 использует соответствующую **nvrtc-builtins64_128.dll** из того же комплекта. **cudart64_12.dll** — CUDA Runtime, **nvcuda.dll** поставляется драйвером NVIDIA. Проверка совместимости выполняется на целевой машине через **load** и **warmup**. [Документация NVIDIA NVRTC](https://docs.nvidia.com/cuda/archive/12.8.2/nvrtc/index.html)
- Явные пути фиксируют загрузку именно перечисленных файлов. Их зависимости разрешает Windows. Для одного каталога результат определяется порядком поиска DLL. Если старый EXE ищет библиотеку по имени, хост может добавить каталог runtime в **PATH** дочернего процесса. Это настройка поиска без фиксации конкретного файла. [Порядок поиска DLL в Windows](https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order)
- Воркеру передаются библиотеки из доверенного локального комплекта. При ошибке загрузки хост сообщает выбранный бекенд и путь. Изменение комплекта библиотек требует перезапуска процесса. Установка драйвера и распространение системных DLL регулируются отдельно.
- На Windows 10/11 работа **WGPU** зависит от графического устройства, драйвера и API, выбранного воркером. Fish Speech использует Vulkan. Для AMD выбирать WGPU у пакета, который его объявляет, и подтверждать доступность через `load` и `warmup` на целевой машине.
- На CUDA и WGPU **--gpu-id pci:0000:01:00.0** либо **--gpu-id luid:7856341201000000** принимают GigaAM, Whisper, OmniVoice, RVC, F5-TTS, Fish Speech, Semantic/Qwen3 и отдельные GPU-сборки Silero. Для F5-TTS и Fish Speech селектор доступен и на TensorRT. LUID действует в текущей сессии Windows. Воркер ищет ровно один физический адаптер до загрузки модели и отклоняет отсутствующий или неоднозначный ID. Без селектора сохраняется выбор бэкенда по умолчанию. Выбор DLL и физического GPU задаются независимо. [Общий загрузчик DLL](crates/native-worker-ipc/src/runtime.rs) · [Выбор GPU](crates/gpu-device-resolver/README.md)

### TensorRT RTX для F5-TTS и Fish Speech

Оба воркера принимают **--backend trt** и абсолютный **--trt-dll** к DLL TensorRT RTX, совместимой с ABI 1.7. Веса, данные IPC и выход WAV остаются теми же. Аргументы бекенда перечислены в **backend_arguments.trt** манифеста пакета. SDK и библиотеки CUDA устанавливаются отдельно.

- **F5-TTS.** Требуется **--cuda-runtime-dll** с абсолютным путём к CUDA Runtime. Выбранная через **--gpu-id** карта привязывается и к потоку сборки движка, и к потоку исполнения. По умолчанию используется CUDA-устройство 0.
- **Fish Speech.** Требуется **--trt-cache-dir** с абсолютным путём к каталогу для движков. Хост создаёт его до запуска воркера. Аргумент **--cuda-runtime-dll** опционален. Физический **--gpu-id** и числовой **--gpu-index** взаимоисключающие. Без явного пути к CUDA Runtime зависимости разрешаются по правилам загрузки Windows.
- Компиляция TensorRT RTX на первой геометрии и при новых длинах может занимать существенно больше времени, чем повторный инференс. Fish Speech переиспользует совместимые движки из каталога, F5-TTS держит прогретые формы в памяти процесса.

[SDK TensorRT RTX для Windows](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/installing.html)

## Подключение к NeuroMita Core

1. **Каталог и установщик.** Подключить индекс фиксированного релиза к AI Hub. Сохранить установленные ревизии воркера и весов, пути к проверенным файлам и выбранный вариант выполнения. Источник каталога у ранней интеграции Beat This! был отдельным `*.install-plan.json` из `Latest`.
2. **Запуск.** Передавать типизированный набор аргументов для выбранной модели и бэкенда. Для Silero сохранить точное значение `flex`, для F5-TTS и Fish Speech добавить вариант `trt` с отдельными путями. `--model-dir` и `--runtime-dir` передавать только сервисам, у которых эти флаги предусмотрены.
3. **Работа.** Использовать один транспорт JSONL и отдельные DTO для ASR, TTS, RVC, Beats, embedding и reranker. Проверять модель по доступному идентификатору или варианту из `capabilities`/`status`. Считать установку готовой к использованию после успешной загрузки и прогрева. При смене выбранного бэкенда запускать новую сессию.
4. **Приёмка в NeuroMita.** С чистого профиля пройти скачивание ZIP и весов, запуск, `capabilities`, `load`, `warmup`, `status`, один реальный `infer` и `shutdown`. Проверить, что текст ошибки и stderr доступны в диагностике. Fish Speech, F5-TTS RU и F5-TTS cross-lingual уже прошли отдельный прогон через IPC на TensorRT RTX с реальными весами. Сквозной запуск из NeuroMita проверяется после подключения адаптеров.
