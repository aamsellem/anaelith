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

## 4. Start the apps

With the [olares-one-market](https://github.com/aamsellem/olares-one-market) apps:

1. On the second One, install the **worker** app (Mistral 5 Flash or DeepSeek-V4.1-Flash) and start it.
2. On the first One, install the **master** app of the same model and start it. It waits for the worker to finish loading.

Keep both apps on the versions published together. The master looks for the worker at `10.0.0.2`. With another address, change it in the
`--node-peer ADDRESS:PORT` option of the master app's settings and leave the port as it is.

Without the apps, the engine takes the same addresses as options: see [the roles](architecture/two-node.md#the-roles).

## When it does not work

| What you see | What to do |
|---|---|
| No `thunderbolt0` | Try another cable or port: a USB-C charging cable fits the port and carries no Thunderbolt. `sudo dmesg \| grep -i thunderbolt` shows `new host found` when the other machine was seen. |
| `thunderbolt0` is there, ping gets no answer | `ip -br addr show thunderbolt0` on both: one side must have `.1`, the other `.2`. Then `sudo nmcli con up tb-node`. |
| Small pings pass, large ones do not | The MTU differs: `ip link show thunderbolt0` must say `mtu 65520` on both. |
| Ping is fine, the master keeps waiting | The worker app is not running or still loading. Its page says when it is ready. |

The worker's port asks for no password. Keep the two machines on a network you trust.

To undo everything: `sudo nmcli con delete tb-node` on both machines.
