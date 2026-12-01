#!/usr/bin/env python3
"""
mininet_topologia.py - Topología del laboratorio (Fig. 2 y Tabla II del documento).

Un único conmutador Open vSwitch (s1) con tres VLAN aisladas:

  VLAN 10  WAN/Acceso  10.10.0.0/24 : bras (AC accel-ppp, 10.10.0.1), cpe1 (cliente
                                      PPPoE legítimo), nodo_wan (adversario)
  VLAN 20  WiFi        10.20.0.0/24 : ap (lado cableado del AP, 10.20.0.1)
  VLAN 99  Gestión     10.99.0.0/24 : bras (.1), ap (.2), olt (.3), sonda (.5), ia (.10)

Además, un puerto espejo (SPAN) copia todo el tráfico de la VLAN 10 hacia la
interfaz de captura de la sonda (sonda-eth1).

El radio WiFi no se emula aquí: el punto de acceso y su segmento inalámbrico
requieren un adaptador físico con hostapd, o mininet-wifi con mac80211_hwsim.
La sonda captura ese segmento con una segunda interfaz inalámbrica en modo monitor.

Requisitos: mininet, Open vSwitch y, en las imágenes de los hosts, accel-ppp y
un cliente PPPoE (rp-pppoe / pppd).   Uso:  sudo python3 mininet_topologia.py
"""
from mininet.cli import CLI
from mininet.log import info, setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch

VLAN_WAN, VLAN_WIFI, VLAN_GESTION = 10, 20, 99


def puerto(switch, host, intf_host):
    """Nombre del puerto del switch conectado a la interfaz indicada del host."""
    link = host.intf(intf_host).link
    return link.intf2.name if link.intf1.node == host else link.intf1.name


def construir():
    net = Mininet(switch=OVSSwitch, controller=None, autoSetMacs=False)
    s1 = net.addSwitch("s1", failMode="standalone")

    # Hosts (la primera interfaz de cada host se crea con su IP principal)
    bras = net.addHost("bras", ip="10.10.0.1/24", mac="00:aa:bb:cc:dd:01")
    cpe1 = net.addHost("cpe1", ip="0.0.0.0", mac="00:1a:2b:3c:4d:01")
    nodo = net.addHost("nodo_wan", ip="0.0.0.0")
    ap = net.addHost("ap", ip="10.20.0.1/24")
    olt = net.addHost("olt", ip="10.99.0.3/24")
    sonda = net.addHost("sonda", ip="10.99.0.5/24")
    ia = net.addHost("ia", ip="10.99.0.10/24")

    # Enlaces: (host, interfaz del host, VLAN de acceso)
    plan = []
    for h in (bras, cpe1, nodo):
        net.addLink(h, s1); plan.append((h, f"{h.name}-eth0", VLAN_WAN))
    net.addLink(ap, s1); plan.append((ap, "ap-eth0", VLAN_WIFI))
    for h in (olt, sonda, ia):
        net.addLink(h, s1); plan.append((h, f"{h.name}-eth0", VLAN_GESTION))
    net.addLink(bras, s1); plan.append((bras, "bras-eth1", VLAN_GESTION))
    net.addLink(ap, s1); plan.append((ap, "ap-eth1", VLAN_GESTION))
    net.addLink(sonda, s1)                      # sonda-eth1: destino del SPAN (sin VLAN)
    net.start()

    # Puertos de acceso etiquetados por VLAN
    for h, intf, vlan in plan:
        s1.cmd(f"ovs-vsctl set port {puerto(s1, h, intf)} tag={vlan}")

    # Direcciones de gestión de los equipos con dos interfaces
    bras.cmd("ip addr add 10.99.0.1/24 dev bras-eth1 && ip link set bras-eth1 up")
    ap.cmd("ip addr add 10.99.0.2/24 dev ap-eth1 && ip link set ap-eth1 up")

    # SPAN: todo el tráfico de la VLAN 10 se copia a sonda-eth1
    p_span = puerto(s1, sonda, "sonda-eth1")
    s1.cmd(f"ovs-vsctl -- --id=@p get port {p_span} "
           f"-- --id=@m create mirror name=span_wan select-all=true select-vlan={VLAN_WAN} output-port=@p "
           f"-- set bridge s1 mirrors=@m")
    sonda.cmd("ip link set sonda-eth1 promisc on")

    # Servicios del laboratorio
    bras.cmd("mkdir -p /var/log/accel-ppp && "
             "accel-pppd -d -c /etc/accel-ppp/accel-ppp.conf -p /run/accel-pppd.pid")
    info("*** Laboratorio listo. VLAN 10 (WAN), 20 (WiFi) y 99 (gestión) aisladas; "
         "SPAN de la VLAN 10 hacia sonda-eth1\n")
    return net


if __name__ == "__main__":
    setLogLevel("info")
    red = construir()
    CLI(red)
    red.stop()
