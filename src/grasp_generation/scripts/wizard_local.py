"""Keep the NVIDIA wizard unchanged. Only expose the URDF's independent joint."""
import viser
import gripper_config_wizard as wizard


def local_server(port):
    server = viser.ViserServer(host='127.0.0.1', port=port)
    print(f'打开 http://127.0.0.1:{server.get_port()}')
    return server


if __name__ == '__main__':
    wizard.create_visualizer = local_server
    wizard.get_joint_names = lambda robot: list(robot.actuated_joint_names)
    wizard.main()
