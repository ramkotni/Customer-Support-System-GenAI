import { ChevronIcon, ModelIcon } from './Icons';
import type { ModelCatalog } from '../types';

interface Props {
  catalog: ModelCatalog | null;
  /** The chosen id, or null before the catalogue has loaded. */
  value: string | null;
  onChange: (id: string) => void;
  /** Locked while an answer is streaming — the turn is already committed. */
  disabled: boolean;
}

/**
 * The model picker in the prompt bar.
 *
 * A native `<select>` on purpose. It is the whole feature in one element:
 * keyboard navigation, screen-reader semantics, `<optgroup>` headings per
 * provider and `disabled` options all come for free, and on a phone it opens
 * the OS picker. A hand-rolled popup would be ~150 lines of focus trapping to
 * land in the same place.
 *
 * Models without a key are shown, disabled, with the reason — so a tester with
 * only an Anthropic key can see that the OpenAI rows exist and why they are
 * not selectable, rather than wondering whether the app supports them at all.
 */
export function ModelPicker({ catalog, value, onChange, disabled }: Props) {
  if (!catalog) {
    return <span className="modelpicker modelpicker--loading">Loading models…</span>;
  }

  if (!catalog.agentEnabled) {
    return (
      <span className="modelpicker modelpicker--off" title="No provider API key is configured on the server, so answers come from the placeholder responder.">
        <ModelIcon /> No model configured
      </span>
    );
  }

  // Provider order follows the catalogue, so the server decides what comes
  // first and the UI needs no hardcoded list of provider names.
  const providers: string[] = [];
  for (const item of catalog.items) {
    if (!providers.includes(item.provider)) providers.push(item.provider);
  }

  return (
    <label className="modelpicker">
      <ModelIcon />
      <select
        className="modelpicker__select"
        value={value ?? ''}
        disabled={disabled}
        aria-label="Model answering your question"
        onChange={(e) => onChange(e.target.value)}
      >
        {providers.map((provider) => (
          <optgroup key={provider} label={providerLabel(provider)}>
            {catalog.items
              .filter((item) => item.provider === provider)
              .map((item) => (
                <option
                  key={item.id}
                  value={item.id}
                  disabled={!item.available}
                  title={
                    item.available
                      ? `${contextLabel(item.contextWindow)} context`
                      : (item.unavailableReason ?? 'Not available')
                  }
                >
                  {item.available
                    ? item.label
                    : `${item.label} — ${item.unavailableReason ?? 'unavailable'}`}
                </option>
              ))}
          </optgroup>
        ))}
      </select>
      <ChevronIcon />
    </label>
  );
}

/** 'anthropic' -> 'Anthropic'. Providers are lowercase ids on the wire. */
function providerLabel(provider: string): string {
  return provider.charAt(0).toUpperCase() + provider.slice(1).replace(/_/g, ' ');
}

function contextLabel(tokens: number): string {
  return tokens >= 1_000_000
    ? `${Math.round(tokens / 1_000_000)}M tokens`
    : `${Math.round(tokens / 1_000)}k tokens`;
}
