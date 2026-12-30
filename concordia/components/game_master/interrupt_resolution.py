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

"""Resolution component for interrupt-driven game master orchestration.

Resolves entity actions into environment mutations and scheduling updates
by parsing entity responses, updating masks and timers, and injecting
action events into the shared event queue.
"""

from collections.abc import Callable, Mapping, Sequence

from absl import logging
from concordia.components import agent as actor_components
from concordia.components.game_master import event_resolution as event_resolution_components
from concordia.components.game_master import interrupt_response_parsing
from concordia.components.game_master import interrupt_scheduling
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component


PUTATIVE_EVENT_TAG = event_resolution_components.PUTATIVE_EVENT_TAG
EVENT_TAG = event_resolution_components.EVENT_TAG

# Decides what really happens: takes the events that an attempted action would
# cause if it simply succeeded, and returns those that do occur.
ActionJudge = Callable[
    [Sequence[interrupt_scheduling.Event]],
    Sequence[interrupt_scheduling.Event],
]


class InterruptResolution(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """Resolves entity actions into environment mutations and scheduling updates.

  Each entity's reply is taken whole from the putative event the engine has the
  game master observe (see `event_resolution.PutativeEvent`). If that event is
  mere text, the replies are found in it by the names of the entities polled.

  For each entity action:
  1. Parses the response to extract action text, mask, and timer.
  2. Updates the entity's mask and timer in the scheduler.
  3. If the action text is non-empty, creates an Event and injects it, or
     whatever events the judge says occur instead.

  The resolved event description is returned for the engine to observe.
  """

  def __init__(
      self,
      player_names: Sequence[str],
      event_tag_for_actions: str = 'action',
      scheduler_component_key: str = (
          interrupt_scheduling.DEFAULT_SCHEDULER_COMPONENT_KEY
      ),
      memory_component_key: str = (
          actor_components.memory.DEFAULT_MEMORY_COMPONENT_KEY
      ),
      pre_act_label: str = (
          event_resolution_components.DEFAULT_RESOLUTION_PRE_ACT_LABEL
      ),
      judge_fn: ActionJudge | None = None,
  ):
    """Initializes the component.

    Args:
      player_names: Names of all participant entities.
      event_tag_for_actions: Tag prefix of the event an action gives.
      scheduler_component_key: The name of the entity scheduler.
      memory_component_key: The name of the memory with the putative events.
      pre_act_label: Prefix of the output in `pre_act`.
      judge_fn: Judges each attempted action before it becomes an event. It is
        given the events the action would cause (one for the action and one per
        extra tag) and returns those that occur: the same ones, others, e.g.
        with another description or a later timestamp, or none. By default every
        action succeeds.
    """
    super().__init__()
    self._judge_fn = judge_fn
    self._player_names = list(player_names)
    self._event_tag_for_actions = event_tag_for_actions
    self._scheduler_key = scheduler_component_key
    self._memory_component_key = memory_component_key
    self._pre_act_label = pre_act_label
    self._active_entity_name: str | None = None
    self._putative_action: str | None = None
    self._replies: Mapping[str, str] | None = None

  def pre_observe(self, observation: str) -> str:
    if isinstance(observation, event_resolution_components.PutativeEvent):
      self._replies = observation.replies
    return ''

  def _get_scheduler(self) -> interrupt_scheduling.EntityScheduler:
    return self.get_entity().get_component(
        self._scheduler_key, type_=interrupt_scheduling.EntityScheduler
    )

  def get_active_entity_name(self) -> str | None:
    """Returns the name of the last entity whose action was resolved."""
    return self._active_entity_name

  def get_putative_action(self) -> str | None:
    """Returns the last putative action text."""
    return self._putative_action

  def _replies_from_memory(self, polled: Sequence[str]) -> dict[str, str]:
    """Finds the replies of the polled entities in the latest putative event.

    The Simultaneous engine wraps each reply as "{name}: {reply}" before joining
    them, and the memory bank replaces newlines with spaces. A reply is therefore
    only ended by the name of another entity that was polled, as nobody else has
    a reply in the text that matters here.

    Args:
      polled: Names of the entities polled in this step.

    Returns:
      The replies found, by entity name.
    """
    memory = self.get_entity().get_component(
        self._memory_component_key,
        type_=actor_components.memory.Memory,
    )
    suggestions = memory.scan(selector_fn=lambda x: PUTATIVE_EVENT_TAG in x)
    if not suggestions:
      return {}

    # Take the most recent suggestion.
    selected = suggestions[-1]
    putative_text = selected[
        selected.find(PUTATIVE_EVENT_TAG) + len(PUTATIVE_EVENT_TAG) :
    ].strip()

    replies = {}
    for name in polled:
      prefix = f'{name}:'
      if prefix not in putative_text:
        continue
      reply = putative_text[putative_text.index(prefix) + len(prefix) :]
      for other_name in polled:
        if other_name != name:
          for sep in (f'\n{other_name}:', f' {other_name}:'):
            if sep in reply:
              reply = reply[: reply.index(sep)]
              break
      replies[name] = reply
    return replies

  def resolve_reply(self, entity_name: str, reply: str) -> str:
    """Resolves one entity's whole reply.

    Updates the entity's mask and timer and injects the events that follow.
    Subclasses can override this to resolve replies in another way.

    Args:
      entity_name: The entity that replied.
      reply: What it replied, without its own name in front.

    Returns:
      A description of what happened, or an empty string if nothing did.
    """
    scheduler = self._get_scheduler()

    # Acting components used with this prefab must not prepend the entity
    # name to responses (e.g., ConcatActComponent with
    # prefix_entity_name=False).
    parsed = interrupt_response_parsing.parse_entity_response(reply)

    self._active_entity_name = entity_name
    self._putative_action = parsed.action_text

    # Update mask.
    scheduler.set_mask(entity_name, parsed.mask)

    # Set timer.
    now = scheduler.get_current_time()
    expiry = now  # Default: fire immediately.
    if parsed.timer_absolute is not None:
      try:
        expiry = scheduler.time_model.parse_absolute_time(
            parsed.timer_absolute, now
        )
      except (ValueError, NotImplementedError):
        logging.warning(
            'Failed to parse absolute time %r for entity %s;'
            ' falling back to duration.',
            parsed.timer_absolute,
            entity_name,
        )
        if parsed.timer_duration_str is not None:
          expiry = scheduler.time_model.add_duration(
              now, parsed.timer_duration_str
          )
    elif parsed.timer_duration_str is not None:
      expiry = scheduler.time_model.add_duration(now, parsed.timer_duration_str)
    timer = interrupt_scheduling.Timer(
        expiry=expiry,
        entity_name=entity_name,
        description=parsed.timer_description,
    )
    scheduler.set_timer(entity_name, timer)

    # Inject action event if the entity did something.
    if not parsed.action_text:
      return ''
    description = f'{entity_name}: {parsed.action_text}'
    # The extra tags give one more event each.
    tags = (f'{self._event_tag_for_actions}.{entity_name}', *parsed.event_tags)
    events = [
        interrupt_scheduling.Event(
            timestamp=now,
            tag=tag,
            source=entity_name,
            description=description,
        )
        for tag in tags
    ]
    if self._judge_fn is not None:
      events = self._judge_fn(events)
    for event in events:
      scheduler.inject_event(event)
    return '\n'.join(dict.fromkeys(event.description for event in events))

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    if action_spec.output_type != entity_lib.OutputType.RESOLVE:
      return ''

    # Non-polled entities may have a reply too (e.g. in an engine that has
    # everyone act at every step), but it should be ignored.
    polled_entities = set(self._get_scheduler().get_current_polled_entities())
    polled = [name for name in self._player_names if name in polled_entities]

    replies, self._replies = self._replies, None
    if replies is None:
      replies = self._replies_from_memory(polled)

    if not replies:
      self._logging_channel({
          'Key': self._pre_act_label,
          'Summary': 'No putative events to resolve.',
          'Value': '',
      })
      return ''

    resolved_parts = []
    for name in polled:
      if name in replies:
        reply = replies[name].strip().removeprefix(f'{name}:').strip()
        if resolved := self.resolve_reply(name, reply):
          resolved_parts.append(resolved)

    result = '\n'.join(resolved_parts) if resolved_parts else ''
    result_for_pre_act = f'{self._pre_act_label}: {result}\n' if result else ''

    self._logging_channel({
        'Key': self._pre_act_label,
        'Summary': result,
        'Value': result,
        'Resolved Entities': [p.split(':')[0] for p in resolved_parts],
    })
    return result_for_pre_act

  def get_state(self) -> entity_component.ComponentState:
    return {
        '_active_entity_name': self._active_entity_name,
        '_putative_action': self._putative_action,
    }

  def set_state(self, state: entity_component.ComponentState) -> None:
    active_name = state.get('_active_entity_name')
    self._active_entity_name = (
        str(active_name) if active_name is not None else None
    )
    putative = state.get('_putative_action')
    self._putative_action = str(putative) if putative is not None else None
