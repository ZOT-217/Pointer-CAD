"""Action-local Qwen hybrid cache, using the existing Qwen3.5 boundary."""

import torch


class ActionDecoder:
    def __init__(self, model, inputs, prefix, max_tokens, max_context, use_cache=True):
        from models.crs_pointercad.backbone_qwen35 import position_ids

        self.model = model
        self.prefix = prefix
        self.use_cache = use_cache
        self.cache = None
        self.history = []
        self.offset = 0
        self.limit = min(max_tokens, max_context - prefix.shape[1])
        if self.limit < 1:
            raise ValueError("generation_context_limit")
        ids = torch.cat(
            (inputs["input_ids"], inputs["input_ids"][:, -1:].expand(1, self.limit)), 1
        )
        self.mask = torch.ones_like(ids)
        self.positions = position_ids(
            model, ids, self.mask, inputs.get("image_grid_thw")
        )

    def step(self, feedback):
        from models.crs_pointercad.backbone_qwen35 import language_forward

        feedback = feedback[None, None].to(self.prefix.dtype)
        if not self.use_cache:
            self.history.append(feedback)
            embeddings = torch.cat((self.prefix, *self.history), 1)
            start, end = 0, embeddings.shape[1]
            kwargs = {}
        else:
            embeddings = (
                torch.cat((self.prefix, feedback), 1)
                if self.cache is None
                else feedback
            )
            start, end = self.offset, self.offset + embeddings.shape[1]
            kwargs = dict(
                use_cache=True,
                past_key_values=self.cache,
                cache_position=torch.arange(start, end, device=embeddings.device),
            )
        positions = None if self.positions is None else self.positions[..., start:end]
        result = language_forward(
            self.model, embeddings, self.mask[:, :end], positions, **kwargs
        )
        if self.use_cache:
            self.cache = getattr(result, "past_key_values", None)
            if self.cache is None:
                raise RuntimeError("generation_kv_cache_missing")
            self.offset = end
        return result.last_hidden_state[0, -1]
