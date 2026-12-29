"""让固定续写与问答题一起运行时仍按原文计算条件似然。"""

from lm_eval.api.task import ConfigurableTask


class PlainContinuation(ConfigurableTask):
    def __init__(self, config):
        # 任务工厂用 class 选择实现，传给 TaskConfig 时只保留任务配置。
        super().__init__(config={k: v for k, v in config.items() if k != "class"})

    def fewshot_context(self, doc, num_fewshot, **kwargs):
        # 不传入整次 CLI 运行的系统指令和聊天模板，保留框架的纯文本拼接逻辑。
        return super().fewshot_context(doc=doc, num_fewshot=num_fewshot)
