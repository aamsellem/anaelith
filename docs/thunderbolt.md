# Joining two machines with a Thunderbolt cable

anaelith can run one model over two machines ([how it works](architecture/two-node.md)). They talk over an ordinary network link, and
a Thunderbolt cable between them is the fast way to have one. This page sets it up on two Olares Ones. It takes about five minutes, once.

You need a Thunderbolt cable (the Olares One has a Thunderbolt 5 port) and a terminal with `sudo` on each machine, over SSH for example.
In what follows the **first One** is the one that serves the API (the master) and the **second One** is the worker.

## 1. Plug the cable in

Straight from one machine to the other, with no dock or hub between them. Then on each One:

```bash
ip -br link | grep thunderbolt
```

A `thunderbolt0` line should show. If there is none, load the driver on both machines and look again:

```bash
sudo modprobe thunderbolt_net
```

## 2. Give each side an address

On the **first One**:

```bash
sudo nmcli con add type ethernet ifname thunderbolt0 con-name tb-node \
  ipv4.method manual ipv4.addresses 10.0.0.1/30 ipv4.never-default yes \
  ipv6.method disabled 802-3-ethernet.mtu 65520 connection.autoconnect yes
sudo nmcli con up tb-node
```

On the **second One**, the same with the other address:

```bash
sudo nmcli con add type ethernet ifname thunderbolt0 con-name tb-node \
  ipv4.method manual ipv4.addresses 10.0.0.2/30 ipv4.never-default yes \
  ipv6.method disabled 802-3-ethernet.mtu 65520 connection.autoconnect yes
sudo nmcli con up tb-node
```

- `never-default` keeps your internet traffic where it was: only what the two machines say to each other takes the cable.
- `mtu 65520` lets large packets through. Set it on both sides.
- NetworkManager keeps the connection, so it comes back after a reboot.
- If your home network already uses `10.0.0.x`, pick another pair, such as `10.99.0.1/30` and `10.99.0.2/30`, and see step 4.

## 3. Check it

From the first One:

```bash
ping -c 5 10.0.0.2
ping -c 3 -M do -s 60000 10.0.0.2   # large packets go through whole
```

Both should answer with no loss. Between our two Ones a small ping takes 0.1 to 0.3 ms.

## 4. Pair the apps

With the [olares-one-market](https://github.com/aamsellem/olares-one-market) apps:

1. On the **second One**, install **Anaelith Worker**. There is nothing to set in it.
2. On the **first One**, install **Anaelith** (1.1.3 or later) and open it. Under **Advanced settings**, turn on **Two Olares Ones**.
   It is off by default, as few people have two.

Anaelith finds the worker over the cable and pairs with it, without a code. The worker then answers to that One alone; its page can have it forget
it. The page of the first One names the link, for instance Thunderbolt 5. If the worker answers on the local network only, the page says so and offers
to use it that way, which is slower: over our Wi-Fi, 31 to 34 tokens/s instead of 54 to 66, and a 26,000-token prompt read in 33 s instead of 12.

That is all. Mistral 5 Flash then joins the list of models on the first One. Each machine downloads its own half the first time, 80 GiB on the first
and 92 GiB on the second. From then on, asking for the model loads it on both machines, about 25 seconds on ours, and asking for another model
gives the second One's GPU back.

The worker has nothing to set: the first One tells it what to download and load. Update the two apps together, as both halves need the same
engine. Anaelith looks for the second One at `10.0.0.2` and `10.0.0.1`; with another address, change `SECOND_ONE` in Anaelith's settings.

DeepSeek-V4.1-Flash still has its own pair of apps, a **master** for the first One and a **worker** for the second. There the address is in the
`--node-peer ADDRESS:PORT` option of the master's settings.

Without the apps, the engine takes the same addresses as options: see [the roles](architecture/two-node.md#the-roles).

## When it does not work

| What you see | What to do |
|---|---|
| No `thunderbolt0` | Try another cable or port: a USB-C charging cable fits the port and carries no Thunderbolt. `sudo dmesg \| grep -i thunderbolt` shows `new host found` when the other machine was seen. |
| `thunderbolt0` is there, ping gets no answer | `ip -br addr show thunderbolt0` on both: one side must have `.1`, the other `.2`. Then `sudo nmcli con up tb-node`. |
| Small pings pass, large ones do not | The MTU differs: `ip link show thunderbolt0` must say `mtu 65520` on both. |
| Ping is fine, Anaelith does not find the second One | Anaelith Worker is not running on it: open its page, which says what it waits for. |
| It is paired with another Olares | On the worker's page, have it forget that one. |
| The clocks differ | The two machines must agree to within an hour. |
| "Another version" | Update Anaelith and Anaelith Worker to the versions published together. |
| The second One leaves while a model runs on both | The answer being written stops with an error, and the model is refused with the reason until the second One is back. The other models go on. |
| DeepSeek's master keeps waiting | The worker app is not running or still loading. Its page says when it is ready. |

The port of the engine's link asks for no password. Keep the two machines on a network you trust.

To undo everything: `sudo nmcli con delete tb-node` on both machines.
