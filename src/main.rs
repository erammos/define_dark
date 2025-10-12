mod renderer;
use core::ffi;
use std::{ffi::c_char, io::Cursor, mem::offset_of};

use ash::{
    Device, Entry, Instance,
    ext::debug_utils,
    khr::{surface, swapchain, xlib_surface},
    vk,
};
use glam::Mat4;
use image::GenericImageView;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    platform::x11::EventLoopBuilderExtX11,
    raw_window_handle::{HasDisplayHandle, HasRawDisplayHandle, HasWindowHandle},
    window::{Window, WindowId},
};

use crate::renderer::Renderer;

// Our main app struct is now very simple
#[derive(Default)]
struct App {
    window: Option<Window>,
    renderer: Option<Renderer>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // Create our state when the app starts up
        if self.renderer.is_none() {
            // Create the window
            let window = event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Define Dark")
                        .with_inner_size(winit::dpi::LogicalSize::new(800.0, 600.0)),
                )
                .unwrap();

            // Create the renderer, passing it a reference to the window
            self.renderer = Some(Renderer::new(&window));
            self.window = Some(window);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                println!("The close button was pressed; stopping");
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                self.renderer.as_ref().unwrap().draw_frame();
                self.window.as_ref().unwrap().request_redraw();
            }
            _ => (),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.renderer.as_mut().unwrap().cleanup();
    }
}

fn main() {
    let event_loop = EventLoop::builder().with_x11().build().unwrap();
    //let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    let _ = event_loop.run_app(&mut app);
}
