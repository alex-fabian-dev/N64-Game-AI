local controller_state = joypad.get()

    print("Controller Options:")
    for button_name, value in pairs(controller_state) do
        print(button_name)
    end