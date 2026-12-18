"""One simulation-only bracket geometry for USD, robot_state_publisher and cuRobo."""
from math import pi
from pathlib import Path
import xml.etree.ElementTree as ET

# In link_4, X is up when the six joint angles are zero.
HEIGHT = .150
PITCH = .310
BRACKET = (
    ('foot', (.034, 0, .047), (.010, .050, .032)),
    ('post', (.088, 0, .047), (.104, .014, .018)),
    ('seat', (.135, 0, .047), (.007, .068, .025)),
)


def mounted_robot(urdf):
    robot = ET.parse(urdf).getroot()
    joint = robot.find("joint[@name='joint_camera_mount']/origin")
    joint.set('xyz', f'{HEIGHT} 0 0.047')
    joint.set('rpy', f'{pi} {-pi/2-PITCH} 0')
    wrist = robot.find("link[@name='link_4']")
    for name, center, size in BRACKET:
        part = ET.SubElement(wrist, 'visual', name='camera_'+name)
        ET.SubElement(part, 'origin', xyz=' '.join(map(str, center)))
        ET.SubElement(ET.SubElement(part, 'geometry'), 'box', size=' '.join(map(str, size)))
        mat = ET.SubElement(part, 'material', name='bracket_'+name)
        ET.SubElement(mat, 'color', rgba='0.22 0.30 0.38 1')
    return robot


def robot_xml(urdf):
    robot = mounted_robot(urdf)
    for mesh in robot.iter('mesh'):
        name = mesh.get('filename')
        if name.startswith('../meshes/'):
            mesh.set('filename', 'package://rm_description/meshes/'+Path(name).name)
    return ET.tostring(robot, encoding='unicode')
