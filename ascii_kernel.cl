// ascii_kernel.cl

__kernel void convert_to_ascii(
    __global const uchar* image_in,
    __global const char* ascii_map,
    const int map_length,
    const int width,
    __global char* text_out
) {
    // Get the unique ID for this kernel instance (corresponds to a pixel)
    int id = get_global_id(0);

    // Get the pixel intensity value
    uchar intensity = image_in[id];

    // Map the intensity to an index in the ASCII character map
    // The calculation is: (intensity / 255.0) * (map_length - 1)
    int index = (int)((float)intensity / 255.0f * (float)(map_length - 1));

    // To replicate the horizontal flip, we need to calculate the destination index.
    int row = id / width;
    int col = id % width;
    int flipped_col = width - 1 - col;
    int dest_id = row * width + flipped_col;

    // Write the corresponding ASCII character to the output buffer at the flipped position
    text_out[dest_id] = ascii_map[index];
}
