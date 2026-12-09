# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Absolute left/right joint commands, native measured state and three ordered RGB views."""

import dataclasses

from openpi import transforms
from openpi.training.config import DataConfigFactory, ModelTransformFactory
from rlinf.models.embodiment.openpi.policies.yam_policy import YamInputs, YamOutputs


@dataclasses.dataclass(frozen=True)
class MaxHubDataConfig(DataConfigFactory):
    def create(self, assets_dirs, model_config):
        # These upstream adapters only validate/repack the 14-D arrays and RGB views.
        # DeltaActions is a separate YAM-specific stage and does not apply to MaxHub.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=transforms.Group(
                inputs=[YamInputs()], outputs=[YamOutputs()]
            ),
            model_transforms=ModelTransformFactory()(model_config),
        )
