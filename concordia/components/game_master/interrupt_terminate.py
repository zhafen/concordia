# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Terminate component for interrupt-driven game master orchestration."""

from concordia.components.game_master import interrupt_scheduling
from concordia.components.game_master import terminate as terminate_components
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component


class InterruptTerminate(terminate_components.Terminate):
  """Ends the simulation when there is nothing left to do.

  That is once no event or timer is left, once the scheduler has reached its
  maximum number of ticks, or once `terminate` was called.
  """

  def __init__(
      self,
      scheduler_component_key: str = (
          interrupt_scheduling.DEFAULT_SCHEDULER_COMPONENT_KEY
      ),
      pre_act_label: str = (
          terminate_components.DEFAULT_TERMINATE_PRE_ACT_LABEL
      ),
  ):
    """Initializes the component.

    Args:
      scheduler_component_key: The name of the entity scheduler.
      pre_act_label: Prefix of the output in `pre_act`.
    """
    super().__init__(pre_act_label=pre_act_label)
    self._scheduler_key = scheduler_component_key

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    if action_spec.output_type != entity_lib.OutputType.TERMINATE:
      return ''
    scheduler = self.get_entity().get_component(
        self._scheduler_key, type_=interrupt_scheduling.EntityScheduler
    )
    if scheduler.is_idle() or scheduler.should_terminate():
      return entity_lib.BINARY_OPTIONS['affirmative']
    return super().pre_act(action_spec)

  def set_state(self, state: entity_component.ComponentState) -> None:
    # Checkpoints made with NeverTerminate have no such entry.
    if 'terminate_now' in state:
      super().set_state(state)
