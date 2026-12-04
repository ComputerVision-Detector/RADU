# Preparation notes

Attempt 1 stopped before neural calls: FC-A processed test contains images from both upstream train and upstream test directories. Looking up every file in upstream test.json raised KeyError for writer13_1.png. The processed 184-page test split was preserved. The source join now uses each manifest image's actual upstream directory and file name, with split-scoped COCO image IDs. No images or labels were replaced. The first script version is preserved as experiment.prepare_attempt01.py on the server. No generation output informed this correction.
