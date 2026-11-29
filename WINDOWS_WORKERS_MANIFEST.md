# Манифест нативных воркеров NeuroMita для Windows x64

Каждый воркер — отдельный Rust-процесс. NeuroMita запускает выбранный EXE, передаёт пути к весам и параметры бекенда, выполняет IPC по stdin/stdout и управляет временем жизни процесса. Инференс и установка по готовому install plan работают без Python. Генератор плана **create_install_plan.py** для произвольного репозитория Hugging Face используется на этапе подготовки артефактов.

## Выпуск и установка

Для всего репозитория закреплён Rust **1.100.0** через **rust-toolchain.toml**. Windows-пакеты также вызывают эту версию явно.

1. Скачать **staged-release-index.json** из [Windows-релиза Vendor-for-burn](https://github.com/Atm4x/Vendor-for-burn/releases/tag/native-workers-v1.0.0). Тег задаёт стабильный адрес. В схеме **1** поля **package_version** и **source_revision** общие, в схеме **2** — свои в каждой записи **packages**. Запись содержит **package_id**, **path**, **size_bytes**, **sha256**. Поле **path** — точное имя ZIP. При повторной сборке той же версии имя может получить суффикс хеша. Команда для проверки происхождения индекса — **gh attestation verify staged-release-index.json --repo Atm4x/Vendor-for-burn**.
2. Скачать ZIP по записи индекса, сверить размер и SHA-256, распаковать в отдельный каталог. Сверить ID пакета, версию, ревизию, **os: windows** и **arch: x86_64** по внутреннему **worker-package.json**. У RVC этот файл называется **worker-manifest.json**. Сверить EXE по **executable.path**, **size_bytes**, **sha256** и проверить заявленные **runtime_files**. У Beat This! EXE лежит в **model/**, SoXR — в **runtime/soxr/0.1.3/soxr.dll**.
3. Установить веса отдельно. **install-plan.json** перечисляет модели, ревизии upstream, аргументы и загрузки с ролью, путём, URL, размером и SHA-256. Beat This! и Silero публикуют сведения о проверенных весах внутри манифеста пакета. У манифестов с перечнем ролей и аргументов установщик берёт URL и хеши из своего плана либо использует уже установленные локальные файлы. Так подаются пользовательские голоса RVC и подготовленные веса Fish Speech. [План OmniVoice](models/omnivoice/install-plan.json) · [План Whisper](models/whisper/install-plan.json) · [План RAG](models/semantic/install-plan.json)
4. Разрешить артефакты в абсолютные пути, выбрать бекенд и подготовить каталоги обмена. EXE запускается напрямую с отдельным значением каждого аргумента. Хост активирует новую установку после проверки IPC, загрузки и прогрева модели.

Пуш в **main** выбирает пакеты по изменениям в **models/<модель>**. Версию задаёт **worker-version.txt** или ввод при ручном запуске. CI выкладывает ZIP в один релиз и обновляет подписанный индекс. При замене старый ZIP удаляется после обновления индекса. [Windows workflow](.github/workflows/build-native-workers-windows.yml)

## Пакеты и запуск

Во всех примерах первый аргумент EXE — **--ipc-stdio**. Бекенд передаётся через **--backend**. Один процесс держит выбранную модель и бекенд. За артефакты, выбор GPU и срок жизни процесса отвечает хост.

| Пакет и EXE | Бекенды Windows-пакета | Аргументы запуска |
| --- | --- | --- |
| **beat-this** · **model/beat-this-rs.exe** | **cpu** (Burn Flex) | **--model-id** с **beat_this_small1** или **beat_this_final1**, **--checkpoint**, **--runtime-dir**, **--input-dir**. |
| **gigaam-v3** · **gigaam-rs.exe** | **cpu**, **cuda**, **wgpu** | **--model-id**, **--checkpoint**, **--input-dir**. Для отдельных моделей **--config**, **--tokenizer** или пара **--raw-tokenizer** и **--e2e-tokenizer**. Для SSL нужен **--output-dir**. |
| **rvc-v2** · **rvc-worker.exe** | **cpu**, **cuda**, **wgpu** | **--voice**, **--hubert**, **--rmvpe**, **--input-dir**, **--output-dir**. Опциональны **--index**, **--gpu-id**, **--batch-size**. |
| **silero-tts** · **silero-tts.exe** | **flex** (Burn Flex) | **--checkpoint**, **--input-dir**, **--output-dir**. Архитектуру и список голосов определяет checkpoint. Отдельные сборки с GPU-фичами могут предоставлять **cuda** и **wgpu**. |
| **f5-tts** · **f5-tts-worker.exe** | **cuda**, **wgpu**, **trt** | **--model-id** с **f5_tts_ru** или **f5_tts_cross_lingual**, **--dit-weights**, **--vocos-weights**, **--vocab**, **--input-dir**, **--output-dir**. Для cross-lingual нужен **--speed-weights**. **--gpu-id** опционален. |
| **fish-speech-1.5** · **fish-speech-worker.exe** | **cuda**, **wgpu**, **trt** | **--semantic-config**, **--semantic-tokenizer**, **--semantic-manifest**, **--semantic-weights**, **--firefly-config**, **--firefly-manifest**, **--firefly-weights**, **--input-dir**, **--output-dir**. Опциональны **--gpu-id**, **--gpu-index** (взаимоисключающие) и **--seed**. |
| **omnivoice** · **omnivoice-worker.exe** | **cpu**, **cuda**, **wgpu** | **--model-id omnivoice**, **--checkpoint**, **--config**, **--tokenizer**, **--codec-checkpoint**, **--codec-config**, **--input-dir**, **--output-dir**. |
| **whisper** · **whisper-worker.exe** | **cpu**, **cuda**, **wgpu** | **--model-id** с **whisper_large_v3_turbo** или **whisper_large_v3**, **--checkpoint**, **--tokenizer**, **--generation-config**, **--input-dir**. |
| **semantic** · **semantic-worker.exe** | Qwen3 на **cpu**, **cuda**, **wgpu**. BERT, DistilBERT, RoBERTa и XLM-R на **cpu** через Candle. | **--task embedding** либо **--task reranker**, **--model-id**, **--checkpoint**, **--config**, **--tokenizer**. Для CUDA/WGPU Qwen3 доступен **--gpu-id**. Опции pooling, префиксов и классификации задаются для конкретной модели. |

Пакет **gigaam-v3** также декларирует V4 и multilingual. Точные ID и роли артефактов для выбранной модели берутся из её записи в манифесте пакета. Поддержка произвольного пути к файлу действует для checkpoint с совместимой архитектурой.

## Транспорт и жизненный цикл

- Один объект UTF-8 JSON на строку с завершающим LF. Запрос содержит **version: 1**, UUID **id**, **command** и объект **payload**. stdout передаёт ответы IPC, stderr — диагностику. Рабочий предел входного кадра — 1 МиБ. Размер допустимого кадра ответа хост учитывает отдельно, особенно для батчей эмбеддингов.
- Ответ содержит те же **version** и **id**, флаг **ok**, **result** и **error**. Успешный ответ имеет **error: null**. Ошибка команды имеет **ok: false**, **result: null** и текстовое **error**. Хост проверяет версию и UUID. При битом кадре, EOF или аварии хост пересоздаёт процесс при необходимости.
- Штатная последовательность — **capabilities → load → warmup → status → infer**. **Status** возвращает **started**, **loaded** или **ready**. Модель остаётся в процессе для следующих команд. **Unload** освобождает модель. **Shutdown** возвращает ответ и завершает процесс.
- **Load** получает **{"model_id":"…"}** у Beat This!, GigaAM, OmniVoice, Whisper и Semantic. У RVC, Silero, F5-TTS и Fish Speech payload равен **{}**. **Capabilities**, **warmup**, **status**, **unload** и **shutdown** получают **{}**. Beat This!, GigaAM, RVC, OmniVoice, Whisper и Semantic отвечают полями **loaded** и **warm**. F5-TTS и Fish Speech возвращают пустой **result**, Silero возвращает текущий статус. Универсальная проверка готовности использует **ok** и фазу **ready**.
- Воркеры выполняют команды последовательно. Хост задаёт таймауты холодной загрузки, прогрева, инференса и завершения. Принудительная отмена выполняется завершением процесса. При смене бекенда, GPU или набора DLL хост запускает новый процесс. RVC отдельно поддерживает смену голоса внутри процесса.

Пример загрузки и проверки готовности Whisper:

~~~json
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

## Внешний бекенд и DLL

| Аргумент | Поведение |
| --- | --- |
| **--backend-path <абсолютный путь>** | Существующий каталог регистрируется в Windows DLL search path текущего процесса. Существующий файл DLL загружается так же, как при **--runtime-dll**. |
| **--runtime-dll <абсолютный путь к DLL>** | Повторяемый аргумент. Воркер загружает перечисленные файлы до инициализации GPU, сверяет фактические пути модулей и отклоняет конфликт с одноимённой загруженной DLL из другого каталога. |
| **--backend cuda**, **--backend wgpu** или **--backend trt** | Выбирает скомпилированный бекенд. CPU/Flex отклоняет параметры GPU-библиотек. Передача файла DLL не меняет тип бекенда. |

Новые GPU-пакеты объявляют **native_runtime** с полями **backends**, **backend_path**, **runtime_dll**. У опубликованного RVC версии **1.0.0** оба флага уже работают. Для остальных пакетов установщик проверяет поле **native_runtime** конкретного ZIP. Версия пакета может сохраняться при пересборке, поэтому для точной идентификации используются также **source_revision** и SHA-256. **--runtime-dir** у Beat This! указывает корень комплектной SoXR, у GigaAM принят для совместимости запуска. Общий GPU-аргумент для каталога называется **--backend-path**.

Пример запуска Whisper с явными путями:

~~~powershell
$workerArgs = @(
  '--ipc-stdio', '--backend', 'cuda',
  '--backend-path', 'D:\CUDA\v12.8\bin',
  '--runtime-dll', 'D:\CUDA\v12.8\bin\nvrtc64_120_0.dll',
  '--runtime-dll', 'D:\CUDA\v12.8\bin\cudart64_12.dll',
  '--model-id', 'whisper_large_v3_turbo',
  '--checkpoint', 'D:\Models\Whisper\model.safetensors',
  '--tokenizer', 'D:\Models\Whisper\tokenizer.json',
  '--generation-config', 'D:\Models\Whisper\generation_config.json',
  '--input-dir', 'D:\WorkerData\Whisper\Input'
)
& 'D:\Workers\whisper-worker.exe' @workerArgs
~~~

- **NVRTC** компилирует CUDA-ядра во время работы. В CUDA 12.x DLL обычно называется **nvrtc64_120_0.dll**. CUDA 12.8 использует соответствующую **nvrtc-builtins64_128.dll** из того же комплекта. **cudart64_12.dll** — CUDA Runtime, **nvcuda.dll** поставляется драйвером NVIDIA. Проверка совместимости выполняется на целевой машине через **load** и **warmup**. [Документация NVIDIA NVRTC](https://docs.nvidia.com/cuda/archive/12.8.2/nvrtc/index.html)
- Явные пути фиксируют загрузку именно перечисленных файлов. Их зависимости разрешает Windows. Для одного каталога результат определяется порядком поиска DLL. Если старый EXE ищет библиотеку по имени, хост может добавить каталог runtime в **PATH** дочернего процесса. Это настройка поиска без фиксации конкретного файла. [Порядок поиска DLL в Windows](https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order)
- Воркеру передаются библиотеки из доверенного локального комплекта. При ошибке загрузки хост сообщает выбранный бекенд и путь. Изменение комплекта библиотек требует перезапуска процесса. Установка драйвера и распространение системных DLL регулируются отдельно.
- **WGPU** использует поддерживаемый графический драйвер. Fish Speech в текущем WGPU-воркере выбирает Vulkan. На AMD используется WGPU там, где он скомпилирован для данного воркера. F5-TTS и Fish Speech поддерживают **--backend trt** в пакетах, собранных с **worker-trt**.
- Все GPU-варианты ASR/TTS worker (Whisper, GigaAM, RVC, Silero, OmniVoice, F5-TTS и Fish Speech) принимают **--gpu-id pci:0000:01:00.0** или **--gpu-id luid:7856341201000000**. Для F5-TTS и Fish Speech этот флаг работает также с **trt**. Fish Speech сохраняет числовой **--gpu-index**, но он взаимоисключающий с **--gpu-id**. Селектор проверяется до загрузки модели; без него сохраняется исторический выбор по умолчанию. Изменение GPU требует нового процесса. Semantic не входит в этот cutover. Выбор DLL и физического GPU независимы. [Общий загрузчик DLL](crates/native-worker-ipc/src/runtime.rs) · [Выбор GPU](crates/gpu-device-resolver/README.md)

### TensorRT RTX для F5-TTS и Fish Speech

Оба воркера принимают **--backend trt** и абсолютный **--trt-dll** к DLL TensorRT RTX, совместимой с ABI 1.7. Веса, данные IPC и выход WAV остаются теми же. Аргументы бекенда перечислены в **backend_arguments.trt** манифеста пакета. SDK и библиотеки CUDA устанавливаются отдельно.

- **F5-TTS.** Требуется **--cuda-runtime-dll** с абсолютным путём к CUDA Runtime. **--gpu-id** для F5-TTS применяется к режимам **cuda**, **wgpu** и **trt**. Для TensorRT выбранный CUDA ordinal устанавливается как в потоке сборки, так и в потоке исполнения. Без селектора используется CUDA 0.
- **Fish Speech.** Требуется **--trt-cache-dir** с абсолютным путём к каталогу для движков. Хост создаёт его до запуска воркера. Аргументы **--cuda-runtime-dll**, **--gpu-id** и **--gpu-index** опциональны; два GPU-селектора нельзя комбинировать. Без явного пути к CUDA Runtime зависимости разрешаются по правилам загрузки Windows.
- Компиляция TensorRT RTX на первой геометрии и при новых длинах может занимать существенно больше времени, чем повторный инференс. Fish Speech переиспользует совместимые движки из каталога, F5-TTS держит прогретые формы в памяти процесса.

[SDK TensorRT RTX для Windows](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/installing.html)

## Подключение к NeuroMita Core

Для каждой пары **пакет + модель** хост собирает аргументы запуска из манифеста и выбранной установки. Для каждого сервиса используется свой адаптер payload поверх общей оболочки JSONL. Универсальный запуск с фиксированными **--model-dir**, **--runtime-dir** и одним вариантом **load** не покрывает эти контракты. При подключении конкретного пакета проверяют **capabilities**, фактическую загрузку, прогрев, один реальный **infer** и штатный **shutdown**.
