/* The model picker's options, in one place.

   Every page drew its own, and they had drifted: two treated a provider entry
   as a bare list of names and showed no models at all, and the others fell back
   to the first option, whatever it cost, when the saved model was not listed. */

import { esc } from './escape.js';

/** The model to preselect for a provider: the saved one, else the default. */
export function selectedModel(providers, config, key) {
  return (key === config?.active_provider && config?.active_model)
    || config?.providers?.[key]?.default_model
    || providers?.[key]?.default_model
    || '';
}

/** <option> markup for a provider, best model first, labelled by cost. */
export function modelOptions(providers, config, key) {
  const provider = providers?.[key] || {};
  const models = provider.models || [];
  const selected = selectedModel(providers, config, key);
  const option = (id, note) =>
    '<option value="' + esc(id) + '"' + (id === selected ? ' selected' : '') + '>' +
    esc(id) + (note ? ' (' + esc(note) + ')' : '') + '</option>';
  // A saved model that is no longer offered stays selected. Dropping it would
  // move someone to a model with another price without them choosing it.
  const older = selected && !models.includes(selected) ? option(selected, 'older model') : '';
  return models.map(m => option(m, provider.tiers?.[m])).join('') + older;
}
