"""Lua scripts executed atomically inside Redis.

Both buckets of a tenant (requests/min, tokens/min) are checked and charged in ONE script call:
- one network round trip per request (~0.3-1 ms on a same-zone Redis),
- all-or-nothing: a request rejected on tokens does not consume a request slot,
- no race between pods: Redis runs a script to completion before the next command.

Bucket keys share the ``{tenant}`` hash tag so they land on the same Redis Cluster slot, which
is required for a multi-key script.

Times are milliseconds; refill rates are tokens per millisecond.
"""

TAKE = """
local now = tonumber(ARGV[1])
local r_rate, r_cap = tonumber(ARGV[2]), tonumber(ARGV[3])
local t_rate, t_cap = tonumber(ARGV[4]), tonumber(ARGV[5])
local cost = math.min(tonumber(ARGV[6]), t_cap)
local rcost = math.min(tonumber(ARGV[7] or 1), r_cap)  -- >1 when a pod takes a lease

local function load(key, rate, cap)
  local v = redis.call('HMGET', key, 't', 'ts')
  local tokens, ts = tonumber(v[1]), tonumber(v[2])
  if tokens == nil then return cap end
  if now > ts then tokens = math.min(cap, tokens + (now - ts) * rate) end
  return tokens
end

local r = load(KEYS[1], r_rate, r_cap)
local t = load(KEYS[2], t_rate, t_cap)

local wait = 0
if r < rcost then wait = math.max(wait, (rcost - r) / r_rate) end
if t < cost then wait = math.max(wait, (cost - t) / t_rate) end

local allowed = 0
if wait == 0 then
  r = r - rcost
  t = t - cost
  allowed = 1
end

redis.call('HSET', KEYS[1], 't', tostring(r), 'ts', tostring(now))
redis.call('HSET', KEYS[2], 't', tostring(t), 'ts', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.ceil(r_cap / r_rate) + 1000)
redis.call('PEXPIRE', KEYS[2], math.ceil(t_cap / t_rate) + 1000)
return {allowed, math.ceil(wait), math.floor(r), math.floor(t)}
"""

# After a response we know the real token count. Refund (delta > 0) or charge (delta < 0) the
# difference from the estimate. The bucket may go negative (down to -capacity) so a tenant that
# under-estimated pays it back from future requests.
ADJUST = """
local now = tonumber(ARGV[1])
local rate, cap = tonumber(ARGV[2]), tonumber(ARGV[3])
local delta = tonumber(ARGV[4])
local v = redis.call('HMGET', KEYS[1], 't', 'ts')
local t, ts = tonumber(v[1]), tonumber(v[2])
if t == nil then return 0 end
if now > ts then t = math.min(cap, t + (now - ts) * rate) end
t = math.max(-cap, math.min(cap, t + delta))
redis.call('HSET', KEYS[1], 't', tostring(t), 'ts', tostring(now))
return 1
"""
