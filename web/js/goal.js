// Turns a stay-length forecast + the pet's health fields into an itemised, honest funding goal.
// Cost defaults live in data/meta.json ("costs") and are meant to be edited per shelter.

export function forecastSummary(probs, classDays, capDays) {
  const exp = probs.reduce((s, p, i) => s + p * classDays[i], 0);
  const pLong = probs[3] + probs[4];
  const mode = probs.indexOf(Math.max(...probs));
  const fundDays = Math.max(7, Math.min(capDays, Math.round(exp)));
  const risk = pLong >= 0.6 ? 'High' : pLong >= 0.35 ? 'Medium' : 'Low';
  return { probs, expected_days: exp, p_long: pLong, p_100: probs[4], mode, fund_days: fundDays, risk };
}

export function foodPerDay(pet, costs) {
  if (pet.species === 'cat') return costs.food_per_day.cat;
  return costs.food_per_day.dog[String(pet.MaturitySize || 2)] ?? costs.food_per_day.dog['2'];
}

export function buildBasket(pet, fc, costs) {
  const q = Math.max(1, pet.Quantity || 1);
  const sp = pet.species;
  const items = [];
  const add = (key, label, amount, medical = false, detail = '') =>
    items.push({ key, label, amount: Math.round(amount), medical, detail });

  if (pet.Health === 3) add('serious', 'Treatment for a serious condition', costs.serious_injury * q, true, 'Vet estimate placeholder; shelter can edit');
  else if (pet.Health === 2) add('minor', 'Treatment for a minor injury', costs.minor_injury * q, true);
  if (pet.Vaccinated === 2) add('vacc', 'Core vaccinations', costs.vaccination[sp] * q, true);
  if (pet.Dewormed === 2) add('deworm', 'Deworming', costs.deworming * q, true);
  if (pet.Sterilized === 2 && (pet.Age ?? 12) >= 4) {
    const g = pet.Gender === 1 ? 'm' : 'f';
    add('steril', 'Sterilisation', costs.sterilization[sp][g] * q, true, 'Prevents more strays');
  }
  if ([pet.Vaccinated, pet.Dewormed, pet.Sterilized].includes(3)) add('check', 'Vet check (status unknown)', costs.vet_check * q, true);

  const daily = (foodPerDay(pet, costs) + costs.overhead_per_day) * q;
  add('care', `${fc.fund_days} days of food & shelter care`, daily * fc.fund_days, false,
    `RM ${daily.toFixed(2)}/day x ${fc.fund_days} days (forecast stay, capped at ${costs.cap_days})`);

  const total = Math.ceil(items.reduce((s, i) => s + i.amount, 0) / 10) * 10;
  return { items, total, daily };
}

// Medical items are funded first, then care days.
export function fundedState(basket, raised) {
  let left = raised;
  return basket.items.map(i => {
    const got = Math.max(0, Math.min(i.amount, left));
    left -= got;
    return { ...i, got, funded: got >= i.amount };
  });
}

export function giftOptions(basket) {
  const d = basket.daily;
  const opts = [
    { amount: Math.max(5, Math.round(d * 2)), label: `Feeds for 2 days` },
    { amount: Math.round(d * 7), label: `One week of care` },
  ];
  const med = basket.items.find(i => i.medical);
  if (med) opts.push({ amount: med.amount, label: med.label });
  opts.push({ amount: Math.round(d * 30), label: `A month of care` });
  const seen = new Set();
  return opts.filter(o => o.amount > 0 && !seen.has(o.amount) && seen.add(o.amount)).slice(0, 4);
}
